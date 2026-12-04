"""Create exclusive SB3 policy bundles; no learn() call or training is performed."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from env.observation import OBS_SPEC_PATH
from env.scene import REPO_ROOT, load_env_config
from run_io import environment_digest, sha256_file
from run_io import write_json
from ppo_policy import ObservationSpaceEnv, PublicPolicyInput


def write_manifest(out: Path, model: PPO, history_length: int, *, origin: str, policy_seed=None):
    """Bind a complete pair, its observation contract and exact training step count."""
    write_json(out / "bundle.json", {
        "schema_version": 1, "backend": "sb3", "origin": origin,
        "untrained": model.num_timesteps == 0, "num_timesteps": model.num_timesteps,
        "policy_seed": policy_seed, "history_length": history_length,
        "observation_size": model.observation_space.shape[0],
        "action_scale": load_env_config()["task"]["max_tip_speed"],
        "observation_spec_sha256": sha256_file(OBS_SPEC_PATH),
        "history_config_sha256": sha256_file(REPO_ROOT / "configs/history.yaml"),
        "environment_sha256": environment_digest(),
        "checkpoint": {"file": "policy.zip", "sha256": sha256_file(out / "policy.zip")},
        "normalization": {"file": "vecnormalize.pkl", "sha256": sha256_file(out / "vecnormalize.pkl")},
    })


def create_placeholder(out: Path, config: dict, observations: np.ndarray) -> np.ndarray:
    """Initialize random weights and bootstrap only observation statistics, no optimizer steps.

    observations are raw public packed vectors, collected separately by the checker.
    A shape-only Gym cannot simulate or train, making accidental learn() an error.
    Return the reference deterministic normalized actions for roundtrip verification.
    """
    torch.set_num_threads(1)
    observations = np.asarray(observations, dtype=np.float32)
    if observations.ndim != 2 or len(observations) < 3 or not np.all(np.isfinite(observations)):
        raise ValueError("at least three finite public bootstrap observations required")
    size = observations.shape[1]
    if size != PublicPolicyInput(config["history_length"]).observation_size:
        raise ValueError("bootstrap observation shape differs from declared history")
    out.mkdir(parents=True, exist_ok=False)
    raw = DummyVecEnv([lambda: ObservationSpaceEnv(size)])
    vec = VecNormalize(raw, norm_obs=True, norm_reward=False, clip_obs=config["normalization_clip"])
    try:
        model = PPO("MlpPolicy", vec, n_steps=config["n_steps"], batch_size=config["batch_size"],
                    seed=config["policy_seed"], policy_kwargs={"net_arch": config["net_arch"],
                    "log_std_init": config["log_std_init"]}, device="cpu", verbose=0)
        vec.obs_rms.update(observations)
        vec.training = False
        assert model.num_timesteps == 0
        # Compare identical single-observation execution paths: Torch batched GEMM
        # can differ in last bits from the per-control-call matrix-vector path.
        actions = np.array([model.predict(vec.normalize_obs(obs), deterministic=True)[0]
                            for obs in observations[:3]])
        model.save(str(out / "policy.zip"))
        vec.save(str(out / "vecnormalize.pkl"))
        write_manifest(out, model, config["history_length"], origin="untrained_initialization_no_learn",
                       policy_seed=config["policy_seed"])
        return actions
    finally:
        vec.close()


def package_pair(checkpoint: Path, normalization: Path, out: Path, history_length: int):
    """Copy an existing trusted local pair into a NEW validated single-path bundle."""
    from ppo_policy import PPOPolicy
    model = PPO.load(str(checkpoint), device="cpu")
    if checkpoint.parent != normalization.parent:
        raise ValueError("checkpoint and normalization must belong to the same source directory")
    existing_bundle = checkpoint.parent / "bundle.json"
    run_metadata = checkpoint.parent / "metadata.json"
    if existing_bundle.exists():
        meta = json.loads(existing_bundle.read_text())
        if (meta["checkpoint"]["sha256"] != sha256_file(checkpoint)
                or meta["normalization"]["sha256"] != sha256_file(normalization)
                or meta["history_length"] != history_length):
            raise ValueError("source bundle does not bind this pair/history")
        with PPOPolicy(existing_bundle):
            pass
    elif run_metadata.exists():
        meta = json.loads(run_metadata.read_text())
        scientific = meta.get("environment_hashes", {})
        if not scientific or any(sha256_file(REPO_ROOT / name) != digest for name, digest in scientific.items()):
            raise ValueError("source training metadata must bind the current scientific inputs")
        current = PublicPolicyInput(0)
        width = model.observation_space.shape[0]
        row_width = current.observation_size + current.spec.action_size
        expected_history = 0 if width == current.observation_size else width // row_width
        if width != PublicPolicyInput(expected_history).observation_size:
            raise ValueError("source checkpoint has an unsupported observation/history shape")
        if history_length != expected_history or checkpoint.with_suffix(".pkl") != normalization:
            raise ValueError("source training checkpoint/history must match its paired normalization")
        pairs_path = checkpoint.parent / 'checkpoints.json'
        if not pairs_path.is_file():
            raise ValueError('source training checkpoint requires a committed pair')
        pairs = json.loads(pairs_path.read_text())
        pair = next((pair for pair in pairs if pair['prefix'] == checkpoint.stem), None)
        if (pair is None or sha256_file(checkpoint) != pair['policy_sha256'] or
                sha256_file(normalization) != pair['normalization_sha256'] or
                model.num_timesteps != pair['timesteps']):
            raise ValueError('source training checkpoint pair differs from its manifest')
    else:
        raise ValueError("source pair requires bundle or training-run provenance")
    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(checkpoint, out / "policy.zip")
    shutil.copyfile(normalization, out / "vecnormalize.pkl")
    policy_seed = meta.get('policy_seed') if existing_bundle.exists() else meta.get('ppo_config', {}).get('seed')
    write_manifest(out, model, history_length, origin="packaged_existing_pair", policy_seed=policy_seed)
    with PPOPolicy(out) as policy:
        print(json.dumps({"bundle": str(out), "num_timesteps": model.num_timesteps,
                          "observation_size": policy.observation_size}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--normalization', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--history-length', type=int, default=0)
    args = parser.parse_args()
    package_pair(args.checkpoint, args.normalization, args.output, args.history_length)


