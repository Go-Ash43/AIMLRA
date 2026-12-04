"""Deterministic public-observation policy loading with bundled frozen statistics.

SB3 bundle paths identify policy.zip, vecnormalize.pkl and bundle.json together.
No training operation is performed here. Physical outputs are requested planar
velocities; the core remains responsible for its unchanged norm/rate limits.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from env.observation import OBS_SPEC_PATH, ObservationSpec
from env.scene import REPO_ROOT, load_env_config
from run_io import environment_digest, sha256_file
from scripted import HIDDEN


class ObservationSpaceEnv(gym.Env):
    """Shape-only adapter needed to attach saved VecNormalize; never simulates."""

    def __init__(self, size: int):
        self.observation_space = spaces.Box(-np.inf, np.inf, (size,), dtype=np.float32)
        self.action_space = spaces.Box(-1., 1., (2,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.zeros(self.observation_space.shape, np.float32), {}

    def step(self, action):
        raise RuntimeError("shape-only normalization adapter must not be stepped")


class PublicPolicyInput:
    """Same packing/history semantics as frozen Gym/HistoryWrapper, outside env/."""

    def __init__(self, history_length: int):
        if type(history_length) is not int or history_length < 0:
            raise ValueError("history_length must be a nonnegative integer; zero is current observation")
        self.spec = ObservationSpec.load()
        self.history_length = history_length
        self.env_config = load_env_config()
        self.action_scale = float(self.env_config["task"]["max_tip_speed"])
        self.observation_size = (len(self.spec.names) if history_length == 0
                                 else history_length * (len(self.spec.names) + self.spec.action_size))
        self.reset()

    def reset(self) -> None:
        """Clear every previous-episode observation, timestamp and requested action."""
        self._rows = None
        self._previous_action = np.zeros(2, dtype=np.float32)
        self._last_t = None

    def observation(self, state: dict[str, Any]) -> np.ndarray:
        """Consume one strictly increasing public state, with oldest-first history."""
        if HIDDEN.intersection(state):
            raise ValueError("hidden physics/evaluator truth must not enter policy input")
        t = float(state["t"])
        if not np.isfinite(t) or (self._last_t is not None and t <= self._last_t):
            raise ValueError("policy timestamps must be finite and strictly increasing; reset between episodes")
        packed = self.spec.pack(state, self.env_config["counter"]["x_max"])
        self._last_t = t
        if not self.history_length:
            return packed
        row = np.r_[packed, self._previous_action].astype(np.float32)
        if self._rows is None:
            self._rows = np.tile(row, (self.history_length, 1))
        else:
            self._rows[:-1] = self._rows[1:]
            self._rows[-1] = row
        return self._rows.ravel().copy()

    def act_state(self, state: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        """Return physical request and the exact packed observation used to make it."""
        observation = self.observation(state)
        command = self.act(observation)
        self._previous_action = (command / self.action_scale).astype(np.float32)
        return command, observation

    def checked_observation(self, observation) -> np.ndarray:
        value = np.asarray(observation, dtype=np.float32)
        if value.shape != (self.observation_size,) or not np.all(np.isfinite(value)):
            raise ValueError("policy requires one finite raw observation of the bundled shape")
        return value


class PPOPolicy(PublicPolicyInput):
    """SB3 checkpoint plus its frozen VecNormalize, selected by one bundle path."""

    def __init__(self, path: Path | str):
        path = Path(path)
        manifest = path / "bundle.json" if path.is_dir() else path
        self.bundle_path = manifest
        self.metadata = json.loads(manifest.read_text())
        meta = self.metadata
        if meta.get("schema_version") != 1 or meta.get("backend") != "sb3":
            raise ValueError("unsupported SB3 policy bundle")
        if meta.get("observation_spec_sha256") != sha256_file(OBS_SPEC_PATH):
            raise ValueError("policy observation spec differs from current CPU contract")
        if meta.get("history_config_sha256") != sha256_file(REPO_ROOT / "configs/history.yaml"):
            raise ValueError("policy history contract differs from current CPU contract")
        if meta.get("environment_sha256") != environment_digest():
            raise ValueError("policy environment freeze differs")
        super().__init__(meta["history_length"])
        if meta["observation_size"] != self.observation_size or meta["action_scale"] != self.action_scale:
            raise ValueError("policy observation shape or physical action scale differs")
        files = {}
        for key in ("checkpoint", "normalization"):
            name, digest = meta[key]["file"], meta[key]["sha256"]
            if Path(name).name != name:
                raise ValueError("bundle members must be local basenames")
            files[key] = manifest.parent / name
            if sha256_file(files[key]) != digest:
                raise ValueError(f"policy {key} hash mismatch")
        self._space_env = DummyVecEnv([lambda: ObservationSpaceEnv(self.observation_size)])
        try:
            self.normalization = VecNormalize.load(str(files["normalization"]), self._space_env)
            self.normalization.training = False
            self.normalization.norm_reward = False
            self.model = PPO.load(str(files["checkpoint"]), device="cpu")
            if (self.model.observation_space.shape != (self.observation_size,)
                    or self.model.action_space.shape != (2,)
                    or np.any(self.model.action_space.low != -1) or np.any(self.model.action_space.high != 1)):
                raise ValueError("checkpoint spaces differ from the normalized CPU contract")
            if self.model.num_timesteps != meta["num_timesteps"]:
                raise ValueError("checkpoint training step count differs from manifest")
            if (self.model.num_timesteps < 0 or type(meta.get("untrained")) is not bool
                    or meta["untrained"] != (self.model.num_timesteps == 0)):
                raise ValueError("checkpoint untrained status differs from actual training step count")
            rms = self.normalization.obs_rms
            if (not self.normalization.norm_obs or np.shape(rms.mean) != (self.observation_size,)
                    or np.shape(rms.var) != (self.observation_size,)
                    or not np.all(np.isfinite(rms.mean)) or not np.all(np.isfinite(rms.var))
                    or np.any(rms.var < 0) or not np.isfinite(rms.count) or rms.count <= 0
                    or not np.isfinite(self.normalization.epsilon) or self.normalization.epsilon <= 0
                    or not np.isfinite(self.normalization.clip_obs) or self.normalization.clip_obs <= 0):
                raise ValueError("invalid observation normalization statistics")
            if not all(np.all(np.isfinite(p.detach().cpu().numpy())) for p in self.model.policy.parameters()):
                raise ValueError("non-finite policy parameters")
        except BaseException:
            self._space_env.close()
            raise

    def act(self, observation) -> np.ndarray:
        """Normalize once using frozen statistics and return deterministic m/s request."""
        raw = self.checked_observation(observation)
        normalized = self.normalization.normalize_obs(raw)
        action, _ = self.model.predict(normalized, deterministic=True)
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (2,) or not np.all(np.isfinite(action)) or np.any(np.abs(action) > 1):
            raise ValueError("checkpoint returned an invalid normalized action")
        return action.astype(float) * self.action_scale

    def close(self):
        self._space_env.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def load_policy(path: Path | str):
    """Dispatch the single configured path; NumPy exports use a checked interchange schema."""
    if Path(path).suffix == ".npz":
        from npz_policy import NumpyPolicy
        return NumpyPolicy(path)
    return PPOPolicy(path)
