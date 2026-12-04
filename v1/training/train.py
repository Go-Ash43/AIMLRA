"""CPU PPO training with bounded workers, paired checkpoints and explicit output paths."""

from __future__ import annotations

import argparse
from functools import partial
import json
from pathlib import Path
import os
import time
import traceback
from typing import Any

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecNormalize

from env.history import load_history_config
from policy_bundle import package_pair
from run_io import source_hashes, run_metadata, write_json, sha256_file
from training.common import PPO_CONFIG, environment_hashes, load_ppo_config
from training.bounded_policy import BoundedMeanPolicy
from training.feasible_reset import make_repaired_env
from training.runtime import DEFAULT_RUNTIME, runtime_contract, check_runtime_resume
from training.safe_vec_env import SafeSubprocVecEnv


def save_pair(model: PPO, vec: VecNormalize, path: Path) -> None:
    """Save policy and matching normalization state with a shared basename."""
    model.save(str(path))
    vec.save(str(path.with_suffix(".pkl")))


def validate_resume_metadata(resume: Path, cfg: dict[str, Any], hashes: dict[str, str]) -> None:
    """Prevent an optional config from misreporting a restored policy's setup or inputs."""
    path = resume.parent / "metadata.json"
    if not path.is_file():
        raise ValueError("resume requires its saved run metadata")
    metadata = json.loads(path.read_text())
    if metadata.get("ppo_config") != cfg or metadata.get("environment_hashes") != hashes:
        raise ValueError("resume configuration or scientific inputs differ from the checkpoint run")


def ppo_options(cfg: dict[str, Any]) -> dict[str, Any]:
    """Preserve historical defaults; optionally limit measured PPO distribution updates."""
    names = ("learning_rate", "n_steps", "batch_size", "n_epochs", "gamma", "gae_lambda",
             "clip_range", "ent_coef", "vf_coef", "max_grad_norm")
    options = {key: cfg[key] for key in names}
    if cfg.get("target_kl") is not None:
        limit = float(cfg["target_kl"])
        if not np.isfinite(limit) or limit <= 0:
            raise ValueError("target_kl must be finite and positive")
        options["target_kl"] = limit
    return options


def journal(path, value):
    """Atomically update only a new run's live status or committed manifest."""
    text = json.dumps(value, indent=2, allow_nan=False)+'\n'
    pending = path.with_name(path.name+'.pending')
    pending.write_text(text)
    os.replace(pending,path)


def commit_pair(model, vec, out, prefix, checkpoints):
    """Publish a checkpoint only after both files exist and have recorded hashes."""
    base = out / prefix
    if base.with_suffix(".zip").exists() or base.with_suffix(".pkl").exists():
        raise FileExistsError(base)
    save_pair(model, vec, base)
    pair = {"prefix": prefix, "timesteps": int(model.num_timesteps),
        "policy_sha256": sha256_file(base.with_suffix(".zip")),
        "normalization_sha256": sha256_file(base.with_suffix(".pkl"))}
    checkpoints.append(pair)
    journal(out / "checkpoints.json", checkpoints)
    return pair


def validate_resume(path, cfg, scientific, variant=None):
    """Require an exact committed pair, declared options and frozen scientific inputs."""
    protocol = json.loads((path.parent / "protocol.json").read_text())
    if protocol["ppo_config"]!=cfg or protocol["scientific_hashes"]!=scientific:
        raise ValueError("resume configuration or scientific inputs differ")
    if variant is not None and protocol.get("variant")!=variant:
        raise ValueError("resume observation/history variant differs")
    pairs = json.loads((path.parent / "checkpoints.json").read_text())
    pair = next((p for p in pairs if p["prefix"]==path.stem), None)
    if pair is None:
        raise ValueError("checkpoint is not committed as a paired artifact")
    if sha256_file(path)!=pair["policy_sha256"] or sha256_file(path.with_suffix(".pkl"))!=pair["normalization_sha256"]:
        raise ValueError("checkpoint pair hash mismatch")
    return pair


class LaunchCallback(BaseCallback):
    """Complete episodes, live status, periodic paired checkpoints and time cap."""

    def __init__(self, out, cfg, seconds, checkpoint_seconds):
        super().__init__()
        self.out, self.cfg, self.seconds = out, cfg, seconds
        self.checkpoint_seconds = checkpoint_seconds
        self.started = self.last_checkpoint = self.last_print = time.perf_counter()
        self.episodes, self.checkpoints = [], []
        self.initial_steps = 0

    def _on_training_start(self):
        self.initial_steps = int(self.model.num_timesteps)

    def _on_step(self):
        now = time.perf_counter()
        for info in self.locals["infos"]:
            if "episode" in info:
                self.episodes.append({"steps": int(self.num_timesteps), "wall_seconds": now-self.started, **info["episode"]})
        if now-self.last_checkpoint>=self.checkpoint_seconds:
            commit_pair(self.model, self.training_env, self.out, f"checkpoint_{self.num_timesteps:09d}", self.checkpoints)
            journal(self.out / "episodes.json", self.episodes)
            self.last_checkpoint = now
        if now-self.last_print>=5.:
            recent = self.episodes[-20:]
            status = {"steps": int(self.num_timesteps), "initial_steps": self.initial_steps,
                "wall_seconds": now-self.started,
                "steps_per_second": (self.num_timesteps-self.initial_steps)/max(now-self.started, 1e-12),
                "complete_episodes": len(self.episodes),
                "mean_return": float(np.mean([e["r"] for e in recent])) if recent else None,
                "mean_contact_fraction": float(np.mean([e["contact_fraction"] for e in recent])) if recent else None,
                "mean_success_rate": float(np.mean([e["is_success"] for e in recent])) if recent else None,
                "checkpoint_pairs": len(self.checkpoints)}
            journal(self.out / "progress.json", status)
            print(json.dumps(status), flush=True)
            self.last_print = now
        return self.seconds is None or now-self.started<self.seconds


def run(output: Path, *, total_steps: int, config_path: Path = PPO_CONFIG,
        workers: int | None = None, history: bool = False, resume: Path | None = None,
        seconds: float | None = None, checkpoint_seconds: float = 180.,
        runtime_config: Path = DEFAULT_RUNTIME, accept_reset_repair: bool = False) -> Path:
    """Train in a new output directory; resume restores parameters and normalization."""
    torch.set_num_threads(1)
    cfg = load_ppo_config(config_path)
    if workers is not None:
        cfg['workers'] = workers
    if type(total_steps) is not int or total_steps < 1 or type(cfg['workers']) is not int or cfg['workers'] < 1:
        raise ValueError('positive integer steps and workers required')
    if not np.isfinite(checkpoint_seconds) or checkpoint_seconds <= 0:
        raise ValueError('positive finite checkpoint interval required')
    if seconds is not None and (not np.isfinite(seconds) or seconds <= 0):
        raise ValueError('positive finite time limit required')
    options = ppo_options(cfg)
    scientific = environment_hashes()
    runtime, contract = runtime_contract(runtime_config)
    variant = 'history' if history else 'base'
    resume = Path(resume).resolve(strict=True) if resume is not None else None
    source_pair = validate_resume(resume, cfg, scientific, variant) if resume else None
    changed_runtime = check_runtime_resume(resume, contract, accept_reset_repair)
    bound = source_hashes()
    out = Path(output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / 'metadata.json', {**run_metadata(), 'ppo_config': cfg,
        'environment_hashes': scientific, 'source_hashes': bound})
    write_json(out / 'protocol.json', {'ppo_config': cfg, 'scientific_hashes': scientific,
        'variant': variant, 'training_runtime': contract, 'requested_steps': total_steps,
        'maximum_seconds': seconds, 'resume_source': str(resume) if resume else None,
        'environment_restart_on_resume': bool(resume), 'reset_contract_changed_on_resume': changed_runtime})
    workers_path = out / 'workers'
    workers_path.mkdir()
    raw = vec = model = None
    try:
        raw = SafeSubprocVecEnv([
            partial(make_repaired_env, rank, cfg['environment_seed'], history, workers_path)
            for rank in range(cfg['workers'])
        ], start_method=cfg['start_method'], worker_timeout=runtime['worker_timeout_seconds'],
            close_timeout=runtime['worker_close_seconds'], failure_directory=workers_path)
        raw.seed(cfg['environment_seed'])
        vec = (VecNormalize.load(str(resume.with_suffix('.pkl')), raw) if resume else
               VecNormalize(raw, gamma=cfg['gamma'], **cfg['normalization']))
        if resume:
            model = PPO.load(str(resume), env=vec, device='cpu')
            if model.num_timesteps != source_pair['timesteps']:
                raise ValueError('checkpoint step count differs from its committed pair')
            if isinstance(model.policy, BoundedMeanPolicy) != bool(cfg.get('bounded_mean', False)):
                raise ValueError('resume policy class differs from configuration')
            model.tensorboard_log = None
            vec.training, vec.norm_reward = True, cfg['normalization']['norm_reward']
        else:
            policy = BoundedMeanPolicy if cfg.get('bounded_mean', False) else 'MlpPolicy'
            model = PPO(policy, vec, seed=cfg['seed'], device='cpu', verbose=0,
                policy_kwargs={'net_arch': cfg['net_arch'], 'log_std_init': cfg.get('log_std_init', 0.)},
                **options)
        vec.seed(cfg['environment_seed'])
        initial = int(model.num_timesteps)
        callback = LaunchCallback(out, cfg, seconds, checkpoint_seconds)
        model.learn(total_steps, callback=callback, reset_num_timesteps=not bool(resume))
        pair = commit_pair(model, vec, out, 'final', callback.checkpoints)
        journal(out / 'episodes.json', callback.episodes)
        vec.training = vec.norm_reward = False
        observations = np.asarray(vec.get_original_obs()).copy()
        expected = model.predict(vec.normalize_obs(observations.copy()), deterministic=True)[0]
        restored = VecNormalize.load(str(out / 'final.pkl'), raw)
        restored.training = restored.norm_reward = False
        reloaded = PPO.load(str(out / 'final.zip'), device='cpu')
        actual = reloaded.predict(restored.normalize_obs(observations.copy()), deterministic=True)[0]
        np.testing.assert_array_equal(actual, expected)
        if source_hashes() != bound:
            raise RuntimeError('run inputs changed during training')
        package_pair(out / 'final.zip', out / 'final.pkl', out / 'bundle',
                     0 if not history else load_history_config()["length"])
        write_json(out / 'summary.json', {'initial_steps': initial, 'final_steps': int(model.num_timesteps),
            'wall_seconds': time.perf_counter() - callback.started, 'episode_count': len(callback.episodes),
            'final_pair': pair, 'reload_identical': True, 'training_quality_assessed': False,
            'reset_contract_changed_on_resume': changed_runtime})
        print(json.dumps({'output': str(out), 'initial_steps': initial,
                          'final_steps': int(model.num_timesteps), 'reload_identical': True}), flush=True)
        return out
    except BaseException as exc:
        journal(out / 'failure.json', {'error': repr(exc), 'traceback': traceback.format_exc(),
            'steps': int(model.num_timesteps) if model is not None else None})
        raise
    finally:
        if vec is not None:
            vec.close()
        elif raw is not None:
            raw.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, required=True)
    parser.add_argument('--workers', type=int)
    parser.add_argument('--history', action='store_true')
    parser.add_argument('--config', type=Path, default=PPO_CONFIG)
    parser.add_argument('--runtime-config', type=Path, default=DEFAULT_RUNTIME)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--seconds', type=float)
    parser.add_argument('--checkpoint-seconds', type=float, default=180.)
    parser.add_argument('--accept-reset-repair', action='store_true')
    args = parser.parse_args()
    run(args.output, total_steps=args.steps, config_path=args.config, workers=args.workers,
        history=args.history, resume=args.resume, seconds=args.seconds,
        checkpoint_seconds=args.checkpoint_seconds, runtime_config=args.runtime_config,
        accept_reset_repair=args.accept_reset_repair)


if __name__ == '__main__':
    main()


