"""Noisy planar pose, causal constant-velocity filtering and geometric contact inference.

The estimator receives only a noisy pose. It has no model, simulation data, hidden
friction/mass/COM or true velocity input. Its independent RNG belongs to perception.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from env.safety import finite_vector


def wrap_angle(angle: float) -> float:
    """Map a finite angle to [-pi, pi)."""
    if not np.isfinite(angle):
        raise ValueError("angle must be finite")
    return float((angle + np.pi) % (2 * np.pi) - np.pi)


@dataclass(frozen=True)
class PoseEstimate:
    """Copies of observable planar pose, velocity and their joint covariance."""

    pose: np.ndarray
    velocity: np.ndarray
    covariance: np.ndarray


class PoseSensor:
    """Simulation sensor boundary: add configured Gaussian pose noise, never return truth."""

    def __init__(self, cfg: dict[str, Any], rng: np.random.Generator) -> None:
        self.std = finite_vector(cfg["pose_std"], 3, "pose noise std")
        if np.any(self.std <= 0):
            raise ValueError("sensor noise must be positive")
        self.rng = rng

    def observe(self, true_pose: np.ndarray) -> np.ndarray:
        """Return one noisy position/yaw sample; this method is inside the sensor boundary."""
        pose = finite_vector(true_pose, 3, "sensor pose") + self.rng.normal(0, self.std)
        pose[2] = wrap_angle(pose[2])
        return pose


class PoseFilter:
    """Causal linear Kalman filter with wrapped yaw innovations and a Joseph covariance update."""

    def __init__(self, cfg: dict[str, Any], dt: float) -> None:
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("positive filter timestep required")
        self.dt = dt
        std = finite_vector(cfg["pose_std"], 3, "pose noise std")
        spectral = finite_vector(cfg["acceleration_spectral_density"], 3, "process density")
        vstd = finite_vector(cfg["initial_velocity_std"], 3, "initial velocity std")
        if np.any(std <= 0) or np.any(spectral <= 0) or np.any(vstd <= 0):
            raise ValueError("positive covariance settings required")
        self.F = np.eye(6)
        self.F[:3, 3:] = np.eye(3) * dt
        self.H = np.zeros((3, 6))
        self.H[:, :3] = np.eye(3)
        self.R = np.diag(std ** 2)
        density = np.diag(spectral)
        self.Q = np.block([[density * dt ** 3 / 3, density * dt ** 2 / 2],
                           [density * dt ** 2 / 2, density * dt]])
        self.initial_P = np.diag(np.r_[std ** 2, vstd ** 2])
        self.state: np.ndarray | None = None
        self.P = self.initial_P.copy()

    def reset(self, measurement: np.ndarray) -> PoseEstimate:
        """Initialize from one noisy pose and zero velocity, without true-state assistance."""
        self.state = np.r_[finite_vector(measurement, 3, "pose measurement"), np.zeros(3)]
        self.state[2] = wrap_angle(self.state[2])
        self.P = self.initial_P.copy()
        return self.estimate()

    def update(self, measurement: np.ndarray) -> PoseEstimate:
        """Predict once, then incorporate the next equally spaced noisy pose sample."""
        measurement = finite_vector(measurement, 3, "pose measurement")
        if self.state is None:
            return self.reset(measurement)
        predicted = self.F @ self.state
        covariance = self.F @ self.P @ self.F.T + self.Q
        residual = measurement - self.H @ predicted
        residual[2] = wrap_angle(residual[2])
        innovation_cov = self.H @ covariance @ self.H.T + self.R
        gain = np.linalg.solve(innovation_cov, self.H @ covariance).T
        self.state = predicted + gain @ residual
        self.state[2] = wrap_angle(self.state[2])
        identity = np.eye(6) - gain @ self.H
        self.P = identity @ covariance @ identity.T + gain @ self.R @ gain.T
        self.P = (self.P + self.P.T) / 2
        return self.estimate()

    def estimate(self) -> PoseEstimate:
        """Return copies so callers cannot mutate estimator state."""
        if self.state is None:
            raise RuntimeError("reset the pose filter before reading it")
        return PoseEstimate(self.state[:3].copy(), self.state[3:].copy(), self.P.copy())


def fingertip_slab_gap(tip_xy: np.ndarray, slab_pose: np.ndarray,
                       slab_half_size: np.ndarray, tip_radius: float) -> float:
    """Signed 2D point-to-oriented-slab distance minus the closed-finger face radius."""
    tip = finite_vector(tip_xy, 2, "tip position")
    pose = finite_vector(slab_pose, 3, "slab pose")
    half = finite_vector(slab_half_size, 2, "slab half-size")
    if np.any(half <= 0) or not np.isfinite(tip_radius) or tip_radius < 0:
        raise ValueError("invalid contact geometry")
    c, s = np.cos(pose[2]), np.sin(pose[2])
    local = np.array([[c, s], [-s, c]]) @ (tip - pose[:2])
    outside = np.abs(local) - half
    return float(np.linalg.norm(np.maximum(outside, 0)) + min(float(np.max(outside)), 0) - tip_radius)


class ContactInference:
    """Gap hysteresis with configurable consecutive-sample guards; no true-contact input."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.on_gap, self.off_gap = float(cfg["on_gap"]), float(cfg["off_gap"])
        self.on_samples, self.off_samples = int(cfg["on_samples"]), int(cfg["off_samples"])
        if (not np.all(np.isfinite([self.on_gap, self.off_gap])) or self.on_gap >= self.off_gap
                or min(self.on_samples, self.off_samples) < 1):
            raise ValueError("invalid contact hysteresis")
        self.reset()

    def reset(self) -> None:
        """Reset inferred contact and both consecutive-sample counters."""
        self.contact = False
        self.count = 0

    def update(self, gap: float) -> bool:
        """Update from the currently estimated gap only."""
        if not np.isfinite(gap):
            raise ValueError("contact gap must be finite")
        condition = gap > self.off_gap if self.contact else gap <= self.on_gap
        self.count = self.count + 1 if condition else 0
        required = self.off_samples if self.contact else self.on_samples
        if self.count >= required:
            self.contact = not self.contact
            self.count = 0
        return self.contact
