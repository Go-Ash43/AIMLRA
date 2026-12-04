"""Causal CPU history adapter with explicit episode-boundary and action alignment."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
import yaml
from gymnasium import spaces

from env.scene import REPO_ROOT


def load_history_config() -> dict[str, Any]:
    """Read the shared CPU/future-JAX history convention and configured length."""
    config = yaml.safe_load((REPO_ROOT / "configs/history.yaml").read_text())
    if (config["order"] != "oldest_first_interleaved" or
            config["padding"] != "repeat_initial_observation_zero_action" or
            config["action_alignment"] != "previous_requested"):
        raise ValueError("unsupported history convention")
    return config


class HistoryWrapper(gym.Wrapper):
    """Stack k rows [observation(t), requested_action(t-1)], oldest row first.

    Reset repeats its actual initial observation and zero previous action. A step
    records the normalized request, before core speed/rate limits; no current or
    future action is visible in the returned state before it is requested.
    """

    def __init__(self, env: gym.Env, k: int | None = None) -> None:
        super().__init__(env)
        self.k = load_history_config()["length"] if k is None else k
        if type(self.k) is not int or self.k < 1:
            raise ValueError("history length must be a positive integer")
        if (not isinstance(env.observation_space, spaces.Box) or len(env.observation_space.shape) != 1
                or not isinstance(env.action_space, spaces.Box) or len(env.action_space.shape) != 1):
            raise ValueError("flat Box observations/actions required")
        self.observation_size = env.observation_space.shape[0]
        self.action_size = env.action_space.shape[0]
        row_low = np.r_[env.observation_space.low, env.action_space.low]
        row_high = np.r_[env.observation_space.high, env.action_space.high]
        self.observation_space = spaces.Box(np.tile(row_low, self.k), np.tile(row_high, self.k), dtype=np.float32)
        self._rows: np.ndarray | None = None

    def _row(self, observation: np.ndarray, action: np.ndarray) -> np.ndarray:
        row = np.r_[observation, action].astype(np.float32)
        if row.shape != (self.observation_size + self.action_size,) or not np.all(np.isfinite(row)):
            raise ValueError("finite matching history observation/action required")
        return row

    def reset(self, **kwargs):
        """Drop all previous-episode history, including terminal observations/actions."""
        observation, info = self.env.reset(**kwargs)
        self._rows = np.tile(self._row(observation, np.zeros(self.action_size)), (self.k, 1))
        return self._rows.ravel().copy(), info

    def step(self, action: np.ndarray):
        """Append the new observation and the actual normalized request that led to it."""
        if self._rows is None:
            raise RuntimeError("reset history before stepping")
        action = np.asarray(action, dtype=np.float32).copy()
        if action.shape != (self.action_size,) or not np.all(np.isfinite(action)):
            raise ValueError("finite matching action required")
        if np.any(action < self.action_space.low) or np.any(action > self.action_space.high):
            raise ValueError("history action outside normalized bounds")
        observation, reward, terminated, truncated, info = self.env.step(action)
        self._rows[:-1] = self._rows[1:]
        self._rows[-1] = self._row(observation, action)
        return self._rows.ravel().copy(), reward, terminated, truncated, info
