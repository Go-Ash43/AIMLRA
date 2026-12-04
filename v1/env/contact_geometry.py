"""Fixed geometric-contact persistence from causal known-robot motion and residuals."""

from collections import deque

import numpy as np


class DecelerationState:
    """Two-past-load memory; current motion ends exactly at source+one physics step."""

    def __init__(self, dt: float, threshold: float, hold: int = 2,
                 acceleration_lower: float = -1e6, acceleration_upper: float = 0):
        if (not np.all(np.isfinite([dt, threshold, acceleration_lower, acceleration_upper]))
                or min(dt, threshold) <= 0 or hold != 2 or acceleration_lower > acceleration_upper):
            raise ValueError("finite fixed two-sample deceleration settings required")
        self.dt, self.threshold = dt, threshold
        self.lower, self.upper = acceleration_lower, acceleration_upper
        self.tip = deque(maxlen=3)
        self.loaded = deque(maxlen=hold)

    def reset(self):
        self.tip.clear()
        self.loaded.clear()

    def update(self, tip: np.ndarray, evidence: float | None) -> bool | None:
        tip = np.asarray(tip, dtype=float)
        if tip.shape != (3,) or not np.all(np.isfinite(tip)):
            raise ValueError("finite known-robot tip position required")
        if evidence is not None and (not np.isfinite(evidence) or evidence < 0):
            raise ValueError("finite nonnegative innovation evidence required")
        self.tip.append(tip.copy())
        if evidence is None:
            return None
        current = evidence > self.threshold
        persist = False
        if len(self.tip) == 3:
            acceleration = (self.tip[2][0]-2*self.tip[1][0]+self.tip[0][0])/self.dt**2
            persist = any(self.loaded) and self.lower <= acceleration <= self.upper
        self.loaded.append(current)
        return bool(current or persist)
