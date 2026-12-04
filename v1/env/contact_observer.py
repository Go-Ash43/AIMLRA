"""Causal contact features and calibrated logistic prediction from permitted observations.

Only filtered slab pose/velocity and known robot position, velocity and servo
commands enter this observer. Hidden object parameters and contact labels have
no feature-extraction interface. Labels are used only by offline development fits.
"""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np
from scipy.special import expit

OBSERVATION_SIZE = 34


def _difference(values: np.ndarray, dt: float) -> np.ndarray:
    return np.vstack([np.zeros((1, values.shape[1])), np.diff(values, axis=0) / dt])


def contact_features(observations: np.ndarray, dt: float, family: str,
                     lags: list[int]) -> np.ndarray:
    """Extract current and past features; changing future samples cannot affect earlier rows.

    Column layout: estimated pose[3], estimated velocity[3], tip position[3],
    tip velocity[3], arm q[7], arm qvel[7], servo command[7], estimated gap.
    Arm velocities are deliberately derived from observed joint positions rather
    than taking the separately recorded qvel diagnostic as an extra input.
    """
    obs = np.asarray(observations, dtype=float)
    if (obs.ndim != 2 or obs.shape[1] != OBSERVATION_SIZE or len(obs) == 0
            or not np.all(np.isfinite(obs)) or not np.isfinite(dt) or dt <= 0
            or not lags or any(not isinstance(lag, int) or lag < 0 for lag in lags)):
        raise ValueError("invalid causal contact feature inputs")
    pose, velocity, tip, tipv = obs[:, :3], obs[:, 3:6], obs[:, 6:9], obs[:, 9:12]
    q, command, gap = obs[:, 12:19], obs[:, 26:33], obs[:, 33:34]
    relative = tip[:, :2] - pose[:, :2]
    relativev = tipv[:, :2] - velocity[:, :2]
    base = np.column_stack([gap, relative[:, 1], np.sin(pose[:, 2]), np.cos(pose[:, 2]),
                            relativev, _difference(gap, dt), _difference(velocity[:, :2], dt)])
    if family == "geometry_motion":
        tip_acc = _difference(tipv, dt)
        qd = _difference(q, dt)
        qdd = _difference(qd, dt)
        base = np.column_stack([base, tipv, tip_acc, np.abs(tip_acc), _difference(tip_acc, dt),
                                qd, qdd, command - q, _difference(command, dt), np.sin(q), np.cos(q)])
    elif family != "geometry":
        raise ValueError("unknown contact feature family")
    indices = np.arange(len(obs))
    return np.column_stack([base[np.maximum(indices - lag, 0)] for lag in lags])


class MotionContactObserver:
    """Stream a frozen feature/normalization/model configuration without ground-truth input."""

    def __init__(self, model: dict[str, Any], dt: float) -> None:
        self.model = model
        self.dt = dt
        self.mean = np.asarray(model["mean"], dtype=float)
        self.scale = np.asarray(model["scale"], dtype=float)
        self.coef = np.asarray(model["coefficients"], dtype=float)
        if (self.mean.shape != self.scale.shape or self.coef.shape != self.mean.shape
                or not np.all(np.isfinite(np.r_[self.mean, self.scale, self.coef])) or np.any(self.scale <= 0)):
            raise ValueError("invalid contact observer calibration")
        self.buffer: deque[np.ndarray] = deque(maxlen=max(model["lags"]) + 3)

    def reset(self) -> None:
        """Clear motion history at an episode reset."""
        self.buffer.clear()

    def update(self, observation: np.ndarray) -> tuple[bool, float]:
        """Return current inferred contact and probability using observations up to now only."""
        observation = np.asarray(observation, dtype=float)
        if observation.shape != (OBSERVATION_SIZE,) or not np.all(np.isfinite(observation)):
            raise ValueError("contact observation must contain 34 finite values")
        self.buffer.append(observation.copy())
        features = contact_features(np.asarray(self.buffer), self.dt, self.model["family"], self.model["lags"])[-1]
        normalized = np.clip((features - self.mean) / self.scale, -self.model["feature_clip"], self.model["feature_clip"])
        probability = float(expit(normalized @ self.coef + self.model["intercept"]))
        return bool(probability >= self.model["threshold"]), probability
