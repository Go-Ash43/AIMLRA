"""Causal contact evidence from known-robot prediction residuals and optional noisy geometry."""

from typing import Any

import numpy as np

from env.contact_observer import contact_features


def innovation_features(observations: np.ndarray, innovations: np.ndarray, dt: float,
                        family: str, cfg: dict[str, Any]) -> np.ndarray:
    """Build descriptive motion-event features without receiving any contact labels."""
    obs, residual = np.asarray(observations, dtype=float), np.asarray(innovations, dtype=float)
    if residual.shape != (len(obs), 7) or not np.all(np.isfinite(residual)):
        raise ValueError("finite seven-joint prediction innovations required")
    scale = float(cfg["innovation_scale"])
    threshold, cap = float(cfg["motion_event_threshold"]), int(cfg["event_age_cap"])
    if scale <= 0 or threshold <= 0 or cap < 1:
        raise ValueError("invalid innovation feature settings")
    norm = np.linalg.norm(residual, axis=1)
    logged = np.log1p(np.abs(residual) / scale)
    lognorm = np.log1p(norm / scale)
    age = np.zeros(len(obs))
    for i in range(len(obs)):
        age[i] = 0 if norm[i] > threshold else min((age[i - 1] if i else 0) + 1, cap)
    previous = np.r_[lognorm[0], lognorm[:-1]]
    base = np.column_stack([residual, np.abs(residual), np.sign(residual) * logged,
                            lognorm, lognorm - previous, lognorm * previous, age * dt])
    if family == "geometry_innovation":
        base = np.column_stack([base, contact_features(obs, dt, "geometry", [0])])
    elif family != "innovation":
        raise ValueError("unknown innovation feature family")
    index = np.arange(len(obs))
    return np.column_stack([base[np.maximum(index - int(lag), 0)] for lag in cfg["history_lags"]])
