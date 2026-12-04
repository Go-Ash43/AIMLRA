"""Timestamped contact evidence from known-robot motion; always one physics step delayed."""

from dataclasses import dataclass
from typing import Any

import numpy as np

from env.robot_motion import RobotMotionPredictor
from env.contact_geometry import DecelerationState


@dataclass(frozen=True)
class DelayedContactEstimate:
    """A measurement with the physical source timestamp and actual availability time."""

    contact: bool
    source_time: float
    available_time: float
    evidence: float


class DelayedContactDetector:
    """Contact evidence under known simulated robot dynamics, with explicit latency."""

    def __init__(self, public_config: dict[str, Any], threshold: float,
                 geometry_rule: dict[str, Any] | None = None) -> None:
        if not np.isfinite(threshold) or threshold <= 0:
            raise ValueError("positive evidence threshold required")
        self.predictor = RobotMotionPredictor(public_config)
        self.threshold = float(threshold)
        self.previous_time: float | None = None
        self.geometry = None
        if geometry_rule is not None:
            if geometry_rule.get("acceleration_offset") != 1:
                raise ValueError("source-interval acceleration must be available exactly one step later")
            self.geometry = DecelerationState(self.predictor.dt, self.threshold,
                geometry_rule["hold_physics_steps"], geometry_rule["acceleration_lower"], geometry_rule["acceleration_upper"])

    def reset(self) -> None:
        """Forget history at reset; arm settling supplies the predictor's warmup samples."""
        self.predictor.reset()
        self.previous_time = None
        if self.geometry is not None:
            self.geometry.reset()

    def update(self, time: float, observation: np.ndarray,
                finger_positions: np.ndarray) -> DelayedContactEstimate | None:
        """Consume current encoders/commands; report the preceding timestamp's contact."""
        if not np.isfinite(time):
            raise ValueError("finite sample timestamp required")
        if self.previous_time is not None and not np.isclose(time - self.previous_time, self.predictor.dt, rtol=0, atol=1e-9):
            raise ValueError("contact observations must follow the declared physics cadence")
        source_time = self.previous_time
        residual = self.predictor.update(observation, finger_positions)
        self.previous_time = float(time)
        evidence = None if residual is None else float(np.linalg.norm(residual))
        geometric = None if self.geometry is None else self.geometry.update(np.asarray(observation)[6:9], evidence)
        if residual is None or source_time is None:
            return None
        contact = bool(evidence > self.threshold) if self.geometry is None else geometric
        return DelayedContactEstimate(contact, source_time, float(time), evidence)
