"""Shared edge geometry and the adopted conditional empirical coast barrier.

Controller geometry uses the observable slab body pose and a worst-case COM margin.
Actual COM is accepted only by the separate environment/evaluator fall detector.
This module makes no invariance or continuous-state certification claim.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from env.scene import REPO_ROOT


def finite_vector(value: Any, size: int, name: str) -> np.ndarray:
    """Require a finite one-dimensional vector with the declared length."""
    vector = np.asarray(value, dtype=float)
    if vector.shape != (size,) or not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must contain {size} finite values")
    return vector


def _finite_scalars(*values: float) -> None:
    if not np.all(np.isfinite(values)):
        raise ValueError("geometry and barrier arguments must be finite")


def edge_geometry(pose: np.ndarray, half_size: np.ndarray, edge_x: float,
                  com_offset_abs: float) -> dict[str, float]:
    """Return conservative clearance and signed leading-edge overhang for a planar box.

    COM offsets lie independently in [-c,c] in body x and y, so their largest
    world-x projection is c (abs(cos(yaw)) + abs(sin(yaw))). Overhang is negative
    while the leading edge is still on the counter; it is never clipped for shaping.
    """
    pose = finite_vector(pose, 3, "pose")
    half = finite_vector(half_size, 2, "planar half-size")
    _finite_scalars(edge_x, com_offset_abs)
    if np.any(half <= 0) or com_offset_abs < 0:
        raise ValueError("positive half-sizes and nonnegative COM bound required")
    c, s = abs(float(np.cos(pose[2]))), abs(float(np.sin(pose[2])))
    margin = com_offset_abs * (c + s)
    extent = half[0] * c + half[1] * s
    return {"d": float(edge_x - pose[0] - margin), "com_margin": margin,
            "overhang": float(pose[0] + extent - edge_x)}


def fall_detected(true_com: np.ndarray, nominal_height: float, edge_x: float,
                  max_height_drop: float, com_past_edge: float) -> bool:
    """Environment-only termination from actual COM, including COM-offset episodes."""
    com = finite_vector(true_com, 3, "actual COM")
    _finite_scalars(nominal_height, edge_x, max_height_drop, com_past_edge)
    if max_height_drop <= 0 or com_past_edge < 0:
        raise ValueError("invalid fall thresholds")
    return bool(com[2] < nominal_height - max_height_drop or com[0] > edge_x + com_past_edge)


def h_dist(d: float, delta: float) -> float:
    """Distance barrier using the already COM-adjusted clearance."""
    _finite_scalars(d, delta)
    if delta < 0:
        raise ValueError("delta must be nonnegative")
    return float(d - delta)


@dataclass(frozen=True)
class CoastParameters:
    """Adopted model allowance, kept separate from arm/control/perception delay."""

    eps: float
    tau_h: float
    k: float
    tau_eff: float
    g: float

    def __post_init__(self) -> None:
        _finite_scalars(self.eps, self.tau_h, self.k, self.tau_eff, self.g)
        if min(self.eps, self.tau_h, self.tau_eff) < 0 or self.k < 1 or self.g <= 0:
            raise ValueError("invalid coast calibration")

    @property
    def fixed_margin(self) -> float:
        """Applied speed-independent margin (retained even at zero velocity)."""
        return self.k * self.eps

    @property
    def delay(self) -> float:
        """Arm/control allowance plus the adopted empirical hop allowance."""
        return self.tau_eff + self.k * self.tau_h


def load_coast_parameters(cfg: dict[str, Any]) -> CoastParameters:
    """Load adopted artifacts without altering or refitting either one."""
    with (REPO_ROOT / cfg["params"]["mu_eff_map"]).open(encoding="utf-8") as handle:
        margin = json.load(handle)["coast_margin"]
    with (REPO_ROOT / cfg["safety"]["arm_lag_path"]).open(encoding="utf-8") as handle:
        arm = json.load(handle)
    if margin["form"] != "L":
        raise ValueError("this implementation requires the adopted L margin")
    return CoastParameters(float(margin["eps"]), float(margin["tau_h"]), float(margin["k"]),
                           float(arm["tau_eff"]) + float(cfg["safety"]["perception_delay"]),
                           float(cfg["safety"]["g"]))


def h_coast(d: float, delta: float, velocity: np.ndarray, mu_hat: float,
             parameters: CoastParameters, use_margin: bool = True) -> float:
    """Conditional stopping barrier; receding motion earns no velocity clearance credit.

    use_margin=False is reserved for explicitly labelled release-test ablations.
    Ordinary nominal, learned-bound and oracle variants share the adopted margin.
    """
    velocity = finite_vector(velocity, 2, "planar velocity")
    _finite_scalars(d, delta, mu_hat)
    if mu_hat <= 0 or delta < 0:
        raise ValueError("positive friction bound and nonnegative delta required")
    approaching = max(float(velocity[0]), 0.0)
    fixed = parameters.fixed_margin if use_margin else 0.0
    delay = parameters.delay if use_margin else parameters.tau_eff
    return float(d - delta - fixed - approaching * delay
                 - np.linalg.norm(velocity) * approaching / (2 * mu_hat * parameters.g))


def reference_friction(mu: float, map_path: str | Path) -> float:
    """Convert a supplied set coefficient via the public calibration, without extrapolation.

    Supplying actual episode friction is the oracle adapter's responsibility and
    requires its explicit oracle flag. Non-oracle callers may supply nominal values.
    """
    _finite_scalars(mu)
    with Path(map_path).open(encoding="utf-8") as handle:
        mapping = json.load(handle)["mu_eff_map"]
    grid, ratio = np.asarray(mapping["mu"]), np.asarray(mapping["ratio"])
    if (not np.all(np.isfinite(grid)) or not np.all(np.isfinite(ratio))
            or len(grid) != len(ratio) or np.any(np.diff(grid) <= 0)
            or np.any(ratio <= 0) or not grid[0] <= mu <= grid[-1]):
        raise ValueError("invalid friction map or coefficient outside its calibrated domain")
    return float(mu * np.interp(mu, grid, ratio))
