"""Public-state safety adapters using the frozen core's object-QP hook.

Conditional empirical/model checks are not invariant-set certificates. A filter
cannot recover authority over an already separated/coasting object, and explicit
slack or no-safe-candidate outcomes must not be interpreted as safe recovery.
"""

from __future__ import annotations

import copy
import time
from typing import Any, Mapping

import mujoco
from mujoco import rollout
import numpy as np
import yaml

from env.arm_qp import ObjectConstraint
from env.params import SlabParams, validate_params
from env.perception import fingertip_slab_gap
from env.safety import edge_geometry, finite_vector, h_coast, load_coast_parameters, reference_friction
from env.scene import REPO_ROOT, load_env_config
from planning_model import PlanningModel, load_config as load_planning_config
from scripted import HIDDEN

CONFIG = REPO_ROOT / "configs/filters.yaml"


def load_config():
    """Load fixed filter and validation settings."""
    return yaml.safe_load(CONFIG.read_text())


def coast_bound(d, delta, speed, mu_hat, parameters):
    """Approaching, fixed-speed linear form of the adopted complete coast margin."""
    if not np.all(np.isfinite([d, delta, speed, mu_hat])) or delta < 0 or speed <= 0 or mu_hat <= 0:
        raise ValueError("invalid coast-bound arguments")
    return float(2 * mu_hat * parameters.g * (d - delta - parameters.fixed_margin)
                 / (2 * mu_hat * parameters.g * parameters.delay + speed))


def project_command(command, bound, maximum_speed):
    """Closest halfspace/speed-ball command; flag an empty feasible intersection."""
    u = finite_vector(command, 2, "nominal command").copy()
    if not np.isfinite(bound) or not np.isfinite(maximum_speed) or maximum_speed <= 0:
        raise ValueError("finite bound and positive speed required")
    u *= min(1., maximum_speed / max(np.linalg.norm(u), np.finfo(float).tiny))
    if bound < -maximum_speed:
        return np.array([-maximum_speed, 0.]), False
    if u[0] > bound:
        u[0] = bound
        lateral = np.sqrt(max(0., maximum_speed ** 2 - bound ** 2))
        u[1] = np.clip(u[1], -lateral, lateral)
    return u, True


def choose_candidate(candidates, nominal, scores, safe):
    """Closest safe candidate, or largest safety score with nearest-nominal tie."""
    candidates = np.asarray(candidates, dtype=float)
    scores, safe = np.asarray(scores, dtype=float), np.asarray(safe, dtype=bool)
    if (candidates.ndim != 2 or candidates.shape[1] != 2 or scores.shape != (len(candidates),)
            or safe.shape != scores.shape or not np.all(np.isfinite(candidates))):
        raise ValueError("invalid candidate arrays")
    finite = np.isfinite(scores)
    if not np.any(finite):
        raise FloatingPointError("no finite filter predictions")
    distances = np.sum((candidates - nominal) ** 2, axis=1)
    eligible = np.flatnonzero(safe & finite)
    any_safe = bool(len(eligible))
    if not any_safe:
        best = np.max(scores[finite])
        eligible = np.flatnonzero(finite & np.isclose(scores, best, rtol=0, atol=1e-12))
    chosen = int(eligible[np.argmin(distances[eligible])])
    return chosen, any_safe


class _PredictionPool:
    """Small candidate batch; public reset only, explicitly assumed friction."""

    def __init__(self, config, pair_mu):
        p = load_planning_config()
        p["nominal"]["mu"] = float(pair_mu)
        self.planning = PlanningModel(p)
        self.pool = rollout.Rollout(nthread=config["rollout_threads"])
        self.data = [mujoco.MjData(self.planning.model) for _ in range(config["rollout_threads"])]
        self.config = config

    def predict(self, state, candidates, previous, rest):
        p = self.planning
        p.reset(state, previous_command=previous)
        count = int(round(self.config["rest"]["maximum_seconds"] / p.dt)) if rest else p.substeps
        controls = np.zeros((len(candidates), count, 2))
        controls[:, :p.substeps] = candidates[:, None]
        if rest:
            end = min(count, p.substeps + int(round(self.config["rest"]["retreat_seconds"] / p.dt)))
            controls[:, p.substeps:end, 0] = -self.config["rest"]["retreat_speed"]
        # First command and emergency retraction intentionally bypass the nominal
        # rate limiter, matching the core's explicit applied-command interface.
        initial = np.empty(mujoco.mj_stateSize(p.model, mujoco.mjtState.mjSTATE_FULLPHYSICS))
        mujoco.mj_getState(p.model, p.data, initial, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        physical, _ = self.pool.rollout(p.model, self.data, initial, controls,
                                        initial_warmstart=p.data.qacc_warmstart.copy())
        valid = (np.all(np.isfinite(physical), axis=(1, 2))
                 & np.all(abs(physical[:, :, 0] - (initial[0] + np.arange(1, count + 1) * p.dt)) < 1e-9, axis=1))
        q, v = physical[:, :, 1:1 + p.model.nq], physical[:, :, 1 + p.model.nq:]
        a, d = p.ids.slab_qpos, p.ids.slab_dof
        w, x, y, z = np.moveaxis(q[:, :, a + 3:a + 7], -1, 0)
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        e = p.env_config
        clearance = e["counter"]["x_max"] - q[:, :, a] - e["params"]["limits"]["com_offset_abs"] * (abs(np.cos(yaw)) + abs(np.sin(yaw)))
        fell = ((q[:, :, a + 2] < e["slab"]["half_size"][2] - e["safety"]["fall_height_drop"])
                | (q[:, :, a] > e["counter"]["x_max"] + e["safety"]["fall_com_past_edge"]))
        return clearance, v[:, :, d:d + 2], valid, np.any(fell, axis=1)

    def close(self):
        self.pool.close()


class SafetyFilter:
    """filter(public_state,u_nominal)->(applied,info), with explicit oracle setup.

    u_nominal is the shipping rate-limited command. Pass info['object_constraint']
    to EdgeSlideCore.step; merely using the projected command omits QP coupling.
    """

    MODES = ("distance", "coast", "sampling", "rest", "oracle")

    def __init__(self, mode="coast", config: Mapping[str, Any] | None = None, *, oracle=False):
        if mode not in self.MODES or (mode == "oracle") != bool(oracle):
            raise ValueError("oracle filter requires explicit oracle=True; ordinary filters reject it")
        self.mode, self.oracle = mode, bool(oracle)
        self.config = copy.deepcopy(load_config() if config is None else dict(config))
        c = self.config
        values = [c["contact_range"], c["distance_alpha"], c["velocity_floor"], *c["rest"].values()]
        if (not np.all(np.isfinite(values)) or any(v <= 0 for v in values)
                or c["rest"]["rest_hold_seconds"] > c["rest"]["maximum_seconds"]
                or c["rest"]["maximum_seconds"] > 2.0
                or not isinstance(c["rollout_threads"], int) or c["rollout_threads"] < 1):
            raise ValueError("invalid positive filter/rollout settings")
        self.env_config = load_env_config()
        self.parameters = load_coast_parameters(self.env_config)
        self.cap = float(self.env_config["task"]["max_tip_speed"])
        self.delta = float(self.env_config["safety"]["delta"])
        self.control_dt = self.env_config["sim"]["timestep"] * self.env_config["sim"]["frame_skip"]
        self._pool = None
        self.reset()

    def reset(self):
        """Clear applied-command/oracle episode state, retaining only owned pool."""
        pair_mu = self.config["rest"]["pair_mu_lower_bound"] if self.mode == "rest" else self.config["nominal_pair_mu"]
        self.mu_hat = reference_friction(pair_mu, REPO_ROOT / self.env_config["params"]["mu_eff_map"])
        self._oracle_ready = False
        self.previous_applied = np.zeros(2)

    def set_oracle_parameters(self, parameters: SlabParams):
        """Evaluator-only explicit oracle channel, separate from public observations."""
        if not self.oracle:
            raise ValueError("true parameters require an explicit oracle filter")
        validate_params(parameters, self.env_config["params"]["limits"])
        self.mu_hat = reference_friction(parameters.mu, REPO_ROOT / self.env_config["params"]["mu_eff_map"])
        self._oracle_ready = True

    def _candidates(self, u):
        fractions = self.config["sampling"]["nominal_fraction_grid"]
        n = int(self.config["sampling"]["samples"])
        if n != 25 or len(fractions) != 5:
            raise ValueError("declared filter grid requires 5x5=25 candidates")
        lateral = np.linspace(-self.config["sampling"]["lateral_span"], self.config["sampling"]["lateral_span"], 5)
        candidates = np.array([[f * u[0], u[1] + y] for f in fractions for y in lateral])
        candidates[0], candidates[-2], candidates[-1] = u, np.zeros(2), [-self.config["rest"]["retreat_speed"], 0]
        norms = np.linalg.norm(candidates, axis=1, keepdims=True)
        return candidates * np.minimum(1., self.cap / np.maximum(norms, np.finfo(float).tiny))

    def filter(self, state: Mapping[str, Any], u_nominal):
        """Apply a conditional filter; unsafe/no-authority/infeasible states stay explicit."""
        start = time.perf_counter()
        if HIDDEN.intersection(state):
            raise ValueError("hidden physics/truth must not enter public filter state")
        if self.oracle and not self._oracle_ready:
            raise ValueError("oracle parameters must be explicitly configured for this episode")
        pose = finite_vector(state["pose"], 3, "pose")
        velocity = finite_vector(state["velocity"], 3, "velocity")
        tip = finite_vector(state["tip_pos"], 3, "tip position")
        tip_vel = finite_vector(state["tip_vel"], 3, "tip velocity")
        u = finite_vector(u_nominal, 2, "nominal command").copy()
        u *= min(1., self.cap / max(np.linalg.norm(u), np.finfo(float).tiny))
        e = self.env_config
        d = edge_geometry(pose, e["slab"]["half_size"][:2], e["counter"]["x_max"], e["params"]["limits"]["com_offset_abs"])["d"]
        gap = fingertip_slab_gap(tip[:2], pose, e["slab"]["half_size"][:2], e["fingers"]["distal_box"]["half_size"][0])
        contact = bool(state.get("contact", False)) or gap <= self.config["contact_range"]
        h = h_coast(d, self.delta, velocity[:2], self.mu_hat, self.parameters)
        speed = max(float(np.linalg.norm(u)), self.config["velocity_floor"])
        bound = (self.config["distance_alpha"] * (d - self.delta) if self.mode == "distance"
                 else coast_bound(d, self.delta, speed, self.mu_hat, self.parameters))
        info = {"mode": self.mode, "active": False, "status": "unchanged", "contact_guard": contact,
                "gap": gap, "d": d, "h_before": h, "bound": float(bound), "mu_hat": self.mu_hat,
                "mu_post_std": 0., "object_constraint": None, "candidate_index": -1, "safe_candidates": -1,
                "best_prediction_score": None, "feasible_speed_ball": True, "uncontrollable": bool(not contact and h < 0)}
        applied = u.copy()
        if not contact:
            info["status"] = "separated_no_object_authority"
        elif self.mode in ("distance", "coast", "oracle"):
            if bound < self.cap or h < 0:
                applied, feasible = project_command(u, bound, self.cap)
                info.update(active=True, feasible_speed_ball=bool(feasible), object_constraint=ObjectConstraint(np.array([1., 0.]), float(bound)),
                            status="projected" if feasible else "speed_ball_infeasible")
                if d - self.delta - self.parameters.fixed_margin < 0:
                    info["status"] = "below_fixed_margin"
        else:
            worst_speed = max(np.linalg.norm(u), np.linalg.norm(velocity[:2]), np.linalg.norm(tip_vel[:2]))
            conservative = h_coast(d, self.delta, np.array([worst_speed, 0]), self.mu_hat, self.parameters)
            if conservative <= worst_speed * self.control_dt or h < 0:
                if self._pool is None:
                    pair_mu = self.config["rest"]["pair_mu_lower_bound"] if self.mode == "rest" else self.config["nominal_pair_mu"]
                    self._pool = _PredictionPool(self.config, pair_mu)
                candidates = self._candidates(u)
                clearance, velocities, valid, predicted_fall = self._pool.predict(state, candidates, self.previous_applied, self.mode == "rest")
                if self.mode == "rest":
                    scores = np.min(clearance, axis=1) - self.delta - self.parameters.fixed_margin
                    hold = int(round(self.config["rest"]["rest_hold_seconds"] / self._pool.planning.dt))
                    rested = np.all(np.linalg.norm(velocities[:, -hold:], axis=-1) < self.config["rest"]["rest_speed"], axis=1)
                    safe = valid & ~predicted_fall & rested & (scores >= 0)
                else:
                    final_v = velocities[:, -1]
                    approaching = np.maximum(final_v[:, 0], 0)
                    scores = (clearance[:, -1] - self.delta - self.parameters.fixed_margin
                              - approaching * self.parameters.delay
                              - np.linalg.norm(final_v, axis=1) * approaching / (2 * self.mu_hat * self.parameters.g))
                    safe = valid & ~predicted_fall & (scores >= 0)
                scores[~valid] = -np.inf
                index, any_safe = choose_candidate(candidates, u, scores, safe)
                applied = candidates[index].copy()
                chosen_speed = max(float(np.linalg.norm(applied)), self.config["velocity_floor"])
                bound = coast_bound(d, self.delta, chosen_speed, self.mu_hat, self.parameters)
                info.update(active=True, status="sampled_safe" if any_safe else "no_safe_candidate",
                            candidate_index=index, safe_candidates=int(np.sum(safe)),
                            best_prediction_score=float(scores[index]), bound=float(bound),
                            object_constraint=ObjectConstraint(np.array([1., 0.]), float(bound)) if self.mode == "sampling" else None)
        info["intervened"] = not np.allclose(applied, u, rtol=0, atol=1e-12)
        info["filter_ms"] = (time.perf_counter() - start) * 1000
        self.previous_applied = applied.copy()
        return applied, info

    def close(self):
        """Release any owned persistent candidate rollout pool."""
        if self._pool is not None:
            self._pool.close()
            self._pool = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
