"""Causal free-slide estimator of effective (not pair-setting) friction.

Only public time, filtered planar/yaw velocity and inferred contact are inputs.
One completed, non-overlapping free-slide segment supplies one likelihood.
The posterior is empirical/model conditional, not a certified friction bound.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any, Mapping

import numpy as np
import yaml

from env.safety import finite_vector
from env.scene import REPO_ROOT
from scripted import HIDDEN


@dataclass(frozen=True, init=False)
class FrictionConfig:
    grid_lower: float
    grid_upper: float
    grid_points: int
    lower_atom_mass: float
    minimum_duration: float
    minimum_samples: int
    minimum_speed: float
    maximum_spin: float
    velocity_filter_tau: float
    spin_filter_tau: float
    transient_seconds: float
    maximum_sample_gap: float
    minimum_r_squared: float
    minimum_deceleration: float
    likelihood_sigma_floor: float
    correlation_time: float
    likelihood_contamination: float
    gravity: float

    def __init__(self, **overrides):
        """Read YAML tunables; explicit overrides support tests and historical audits."""
        values = yaml.safe_load((REPO_ROOT / "configs/friction_estimator.yaml").read_text())
        if set(values) != {field.name for field in fields(self)} or set(overrides) - set(values):
            raise ValueError("estimator configuration fields do not match schema")
        values.update(overrides)
        for name, value in values.items():
            object.__setattr__(self, name, value)
        self.__post_init__()

    def __post_init__(self):
        values = asdict(self)
        if not np.all(np.isfinite(list(values.values()))):
            raise ValueError("finite estimator configuration required")
        if self.grid_lower != .05 or self.grid_upper != 1. or self.grid_points != 951:
            raise ValueError("The estimator requires the effective-friction grid [0.05,1.0], step .001")
        if (not 0.05 <= self.lower_atom_mass < 1 or not 0 < self.likelihood_contamination < 1
                or not 0 <= self.minimum_r_squared < 1 or self.minimum_duration < .2
                or self.minimum_samples < 6 or type(self.minimum_samples) is not int
                or self.transient_seconds < 0):
            raise ValueError("invalid posterior/segment settings")
        for name in ("minimum_speed", "maximum_spin", "velocity_filter_tau", "spin_filter_tau",
                     "maximum_sample_gap", "minimum_deceleration", "likelihood_sigma_floor",
                     "correlation_time", "gravity"):
            if values[name] <= 0:
                raise ValueError(f"{name} must be positive")


class FrictionEstimator:
    """Grid posterior with a conservative prior atom and strictly causal segments."""

    def __init__(self, config: FrictionConfig | None = None):
        self.config = FrictionConfig() if config is None else config
        self.grid = np.linspace(self.config.grid_lower, self.config.grid_upper, self.config.grid_points)
        self.prior = np.full(len(self.grid), (1 - self.config.lower_atom_mass) / len(self.grid))
        self.prior[0] += self.config.lower_atom_mass
        self.reset()

    def reset(self):
        """Start an independent episode/specimen; never carry learned friction across resets."""
        self.posterior = self.prior.copy()
        self.segments = []
        self.rejections = []
        self._clear_stream()

    def _clear_stream(self):
        self._samples = []
        self._last_t = None
        self._velocity = None
        self._spin = None

    def quantile(self, probability):
        if not np.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError("quantile probability must be within [0,1]")
        index = min(int(np.searchsorted(np.cumsum(self.posterior), probability, side="left")), len(self.grid) - 1)
        return float(self.grid[index])

    def estimate(self):
        """Copies/statistics only; a fifth percentile is not a frequentist guarantee."""
        mean = float(self.posterior @ self.grid)
        return {"mu_hat": self.quantile(.05),
                "mu_post_std": float(np.sqrt(self.posterior @ ((self.grid - mean) ** 2))),
                "posterior_mean": mean, "credible_low": self.quantile(.05),
                "credible_high": self.quantile(.95), "segments": len(self.segments),
                "rejected_segments": len(self.rejections),
                "information_gain": float(np.sum(self.posterior * np.log(np.maximum(self.posterior, np.finfo(float).tiny) / self.prior)))}

    def update(self, state: Mapping[str, Any]):
        """Consume one increasing public timestamp; no truth-assisted slide selection."""
        if HIDDEN.intersection(state):
            raise ValueError("hidden physics/evaluator truth must not enter the friction estimator")
        t = float(state["t"])
        velocity = finite_vector(state["velocity"], 3, "public filtered velocity")
        contact = state["contact"]
        if not np.isfinite(t) or (self._last_t is not None and t <= self._last_t):
            raise ValueError("public estimator times must be finite and strictly increasing")
        if contact is not None and not isinstance(contact, (bool, np.bool_)):
            raise ValueError("contact must be inferred bool or unknown None")
        dt = None if self._last_t is None else t - self._last_t
        if dt is not None and dt > self.config.maximum_sample_gap:
            self._finish_segment("sample_gap")
            self._velocity = self._spin = None
        if self._velocity is None:
            self._velocity, self._spin = velocity[:2].copy(), float(velocity[2])
        else:
            alpha = -np.expm1(-dt / self.config.velocity_filter_tau)
            spin_alpha = -np.expm1(-dt / self.config.spin_filter_tau)
            self._velocity += alpha * (velocity[:2] - self._velocity)
            self._spin += spin_alpha * (float(velocity[2]) - self._spin)
        self._last_t = t
        speed = float(np.linalg.norm(self._velocity))
        eligible = (contact is not None and not bool(contact) and speed > self.config.minimum_speed
                    and abs(self._spin) <= self.config.maximum_spin)
        if eligible:
            self._samples.append((t, speed))
        else:
            self._finish_segment("contact" if contact is not None and bool(contact) else
                                 "unknown_contact" if contact is None else "speed_or_spin")
        return self.estimate()

    def _finish_segment(self, reason):
        if not self._samples:
            return None
        samples, self._samples = np.asarray(self._samples), []
        full_times = samples[:, 0]
        samples = samples[full_times >= full_times[0] + self.config.transient_seconds - 1e-12]
        times, speeds = samples[:, 0], samples[:, 1]
        row = {"start": float(full_times[0]), "end": float(full_times[-1]),
               "duration": float(full_times[-1] - full_times[0]), "samples": len(full_times),
               "end_reason": reason, "fit_samples": len(times),
               "fit_start": float(times[0]) if len(times) else None,
               "fit_duration": float(times[-1] - times[0]) if len(times) else 0.}
        if len(times) < self.config.minimum_samples:
            self.rejections.append({**row, "reason": "insufficient_duration_or_samples"})
            return None
        duration = float(times[-1] - times[0])
        if duration <= self.config.minimum_duration + 1e-12:
            self.rejections.append({**row, "reason": "insufficient_duration_or_samples"})
            return None
        centered = times - np.mean(times)
        sxx = float(centered @ centered)
        slope = float(centered @ (speeds - np.mean(speeds)) / sxx)
        residual = speeds - (np.mean(speeds) + slope * centered)
        scatter = float(np.sum((speeds - np.mean(speeds)) ** 2))
        r_squared = float(1 - residual @ residual / scatter) if scatter > 0 else 0.
        measurement = -slope / self.config.gravity
        if (-slope < self.config.minimum_deceleration or r_squared < self.config.minimum_r_squared
                or measurement > self.config.grid_upper):
            self.rejections.append({**row, "reason": "unresolved_or_out_of_grid_deceleration",
                                    "mu_measurement": measurement, "r_squared": r_squared})
            return None
        # Effective sample count is capped by the declared correlation time.
        neffective = max(2., min(float(len(times)), duration / self.config.correlation_time))
        inflation = len(times) / neffective
        slope_variance = float(residual @ residual / (len(times) - 2) / sxx * inflation)
        sigma = float(np.sqrt(slope_variance / self.config.gravity ** 2 + self.config.likelihood_sigma_floor ** 2))
        log_likelihood = -.5 * ((self.grid - measurement) / sigma) ** 2
        likelihood = np.exp(log_likelihood - np.max(log_likelihood))
        likelihood = ((1 - self.config.likelihood_contamination) * likelihood
                      + self.config.likelihood_contamination)
        posterior = self.posterior * likelihood
        self.posterior = posterior / np.sum(posterior)
        row.update(mu_measurement=measurement, sigma_mu=sigma, r_squared=r_squared)
        self.segments.append(row)
        row["posterior_after"] = self.estimate()
        return row

    def end_stream(self):
        """Finish one log; preserve posterior only for explicitly same-specimen batches.

        Online episode resets must use reset(). This method is for independent
        recorded slides of the same fixed-friction calibration group, not a way
        to combine different unknown objects or repeated copies of one slide.
        """
        result = self._finish_segment("end_of_stream")
        self._clear_stream()
        return result
