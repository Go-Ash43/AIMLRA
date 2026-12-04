"""Thin Gymnasium adapter around the shared full-arm task core."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from env.core import EdgeSlideCore
from env.observation import ObservationSpec

_OBS_SPEC = ObservationSpec.load()
OBSERVATION_FIELDS = _OBS_SPEC.names


def observation_vector(state: dict[str, Any], edge_x: float) -> np.ndarray:
    """Pack the fixed public observation order, with no true object parameters."""
    return _OBS_SPEC.pack(state, edge_x)


class EdgeSlideEnv(gym.Env):
    """Two normalized velocity actions; all task behavior is delegated to the core."""

    metadata = {"render_modes": []}

    def __init__(self, cfg: dict[str, Any] | None = None) -> None:
        super().__init__()
        self.core = EdgeSlideCore(cfg)
        self.obs_spec = ObservationSpec.load()
        actions = self.obs_spec.document["actions"]
        self.action_space = spaces.Box(actions["low"], actions["high"], (self.obs_spec.action_size,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (len(self.obs_spec.names),), dtype=np.float32)

    def _observation(self, state: dict[str, Any]) -> np.ndarray:
        return self.obs_spec.pack(state, self.core.cfg["counter"]["x_max"])

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        """Seed episode selection independently of perception/controller sampling."""
        super().reset(seed=seed)
        options = {} if options is None else options
        episode_seed = int(self.np_random.integers(2**32))
        state = self.core.reset(episode_seed, options.get("split", "train"), options.get("episode"))
        return self._observation(state), {"contact_age": state["contact_age"]}

    def step(self, action: np.ndarray):
        """Scale normalized actions and call the identical checked core used in evaluation."""
        action = np.asarray(action, dtype=float)
        if action.shape != (2,) or not np.all(np.isfinite(action)) or np.any(np.abs(action) > 1.0 + 1e-7):
            raise ValueError("action must be two finite values in [-1, 1]")
        transition = self.core.step(np.clip(action, -1, 1) * self.core.task["max_tip_speed"])
        return (self._observation(transition.state), transition.reward, transition.terminated,
                transition.truncated, transition.info)
