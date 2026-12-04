"""Nominal, constrained MPPI shooting on the separate MuJoCo model.

The persistent rollout pool never executes the full-arm Python QP. Consumers
apply returned velocities through EdgeSlideCore, preserving its physics checks.
Only public estimates initialize predictions; actual physics are not accepted.
"""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Any, Mapping

import mujoco
from mujoco import rollout
import numpy as np
import yaml

from env.scene import REPO_ROOT
from planning_model import PlanningModel, load_config as load_planning_config

DEFAULT_CONFIG = REPO_ROOT / "configs/mppi.yaml"


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    """Load explicit planner, cost and validation settings."""
    return yaml.safe_load(Path(path).read_text())


def limit_sequences(commands: np.ndarray, previous: np.ndarray,
                    max_speed: float, max_change: float) -> np.ndarray:
    """Project each batched sequence onto planar speed and control-rate limits."""
    commands = np.asarray(commands, dtype=float)
    previous = np.asarray(previous, dtype=float)
    if (commands.ndim != 3 or commands.shape[-1] != 2 or previous.shape != (2,)
            or not np.all(np.isfinite(commands)) or not np.all(np.isfinite(previous))
            or not np.isfinite(max_speed) or not np.isfinite(max_change)
            or min(max_speed, max_change) <= 0 or np.linalg.norm(previous) > max_speed + 1e-12):
        raise ValueError("invalid command sequences or limits")
    result = commands.copy()
    last = np.broadcast_to(previous, (len(result), 2)).copy()
    for t in range(result.shape[1]):
        desired = result[:, t]
        norm = np.linalg.norm(desired, axis=1, keepdims=True)
        desired *= np.minimum(1, max_speed / np.maximum(norm, np.finfo(float).tiny))
        delta = desired - last
        norm = np.linalg.norm(delta, axis=1, keepdims=True)
        last = last + delta * np.minimum(1, max_change / np.maximum(norm, np.finfo(float).tiny))
        result[:, t] = last
    return result


def cost_weights(costs: np.ndarray, temperature: float) -> np.ndarray:
    """Stable normalized exponential weights; reject an entirely invalid batch."""
    costs = np.asarray(costs, dtype=float)
    if costs.ndim != 1 or not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("invalid costs or temperature")
    valid = np.isfinite(costs)
    if not np.any(valid):
        raise FloatingPointError("all MPPI rollouts are invalid")
    weights = np.zeros_like(costs)
    weights[valid] = np.exp(-(costs[valid] - np.min(costs[valid])) / temperature)
    return weights / np.sum(weights)


class MPPI:
    """Receding-horizon B1 controller with an owned, explicitly closed thread pool.

    reset(seed) starts a new independent controller sampling stream. act consumes
    observed_state() and the actual previous rate-limited nominal command. Supply
    that command explicitly when using filters or any external action adapter.
    """

    def __init__(self, config: Mapping[str, Any] | None = None):
        self.config = copy.deepcopy(load_config() if config is None else dict(config))
        c = self.config
        for key in ("horizon", "samples", "rollout_threads"):
            if isinstance(c[key], bool) or not isinstance(c[key], int) or c[key] < 1:
                raise ValueError(f"{key} must be a positive integer")
        if c["samples"] < 2:
            raise ValueError("at least two samples are required")
        self.noise_std = np.asarray(c["noise_std"], dtype=float)
        if self.noise_std.shape != (2,) or not np.all(np.isfinite(self.noise_std)) or np.any(self.noise_std <= 0):
            raise ValueError("noise_std must be a positive finite planar vector")
        scalars = [c["temperature"], c["noise_correlation"], c["initial_speed"], c["initial_lateral_gain"], *c["cost"].values()]
        if (not np.all(np.isfinite(scalars)) or c["temperature"] <= 0
                or not 0 <= c["noise_correlation"] < 1 or c["initial_speed"] <= 0
                or c["initial_lateral_gain"] < 0 or any(x < 0 for x in c["cost"].values())):
            raise ValueError("invalid MPPI scalar configuration")
        self.horizon, self.samples = c["horizon"], c["samples"]
        self.planning = PlanningModel(load_planning_config(REPO_ROOT / c["planning_config"]))
        self.max_speed = float(self.planning.env_config["task"]["max_tip_speed"])
        self.max_change = float(self.planning.env_config["task"]["max_acceleration"] * self.planning.control_period)
        self.nstate = mujoco.mj_stateSize(self.planning.model, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        self._pool = rollout.Rollout(nthread=c["rollout_threads"])
        self._data = [mujoco.MjData(self.planning.model) for _ in range(c["rollout_threads"])]
        self._closed = False
        self.reset(0)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self) -> None:
        """Release persistent worker threads; idempotent."""
        if not self._closed:
            self._pool.close()
            self._closed = True

    def reset(self, seed: int) -> None:
        """Clear plan/history and restart only the controller sampling RNG."""
        self.rng = np.random.default_rng(seed)
        self.plan = None
        self.previous_command = np.zeros(2)
        self.last_info: dict[str, Any] = {}
        self.last_candidates = None

    def _initial_plan(self, state: Mapping[str, Any]) -> np.ndarray:
        pose, tip = np.asarray(state["pose"]), np.asarray(state["tip_pos"])
        half = self.planning.env_config["slab"]["half_size"]
        extent = half[0] * abs(np.cos(pose[2])) + half[1] * abs(np.sin(pose[2]))
        target = self.planning.env_config["counter"]["x_max"] + state["band_target"] - extent
        remaining = max(target - pose[0], 0)
        speed = min(self.config["initial_speed"], remaining / (self.horizon * self.planning.control_period))
        lateral = self.config["initial_lateral_gain"] * (pose[1] - tip[1])
        return np.tile([speed, lateral], (self.horizon, 1))

    def sample_plans(self, mean: np.ndarray, previous: np.ndarray) -> np.ndarray:
        """Draw correlated noise, retain the current plan and include braking."""
        noise = self.rng.normal(size=(self.samples, self.horizon, 2)) * self.noise_std
        rho = self.config["noise_correlation"]
        for t in range(1, self.horizon):
            noise[:, t] = rho * noise[:, t - 1] + np.sqrt(1 - rho * rho) * noise[:, t]
        proposed = mean[None] + noise
        proposed[0] = mean
        proposed[1] = 0
        return limit_sequences(proposed, previous, self.max_speed, self.max_change)

    def predict(self, candidates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Roll out already limited commands; return full physics arrays and validity.

        MuJoCo's rollout returns FULLPHYSICS after each integration step. Repeated
        timestamps reveal divergent trajectories even if their arrays are finite.
        """
        if self._closed:
            raise RuntimeError("MPPI pool is closed")
        p = self.planning
        candidates = np.asarray(candidates, dtype=float)
        if candidates.ndim != 3 or candidates.shape[1:] != (self.horizon, 2) or not np.all(np.isfinite(candidates)):
            raise ValueError("invalid rollout candidates")
        limited = limit_sequences(candidates, p.previous_command, self.max_speed, self.max_change)
        if not np.allclose(candidates, limited, rtol=0, atol=1e-12):
            raise ValueError("rollout candidates must already obey command limits")
        initial = np.empty(self.nstate)
        mujoco.mj_getState(p.model, p.data, initial, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        controls = np.repeat(candidates, p.substeps, axis=1)
        physical, _ = self._pool.rollout(p.model, self._data, initial, controls,
                                        initial_warmstart=p.data.qacc_warmstart.copy())
        expected_time = initial[0] + np.arange(1, controls.shape[1] + 1) * p.dt
        valid = (np.all(np.isfinite(physical), axis=(1, 2))
                 & np.all(np.abs(physical[:, :, 0] - expected_time) < 1e-9, axis=1))
        return physical, valid

    def trajectory_cost(self, physical: np.ndarray, candidates: np.ndarray,
                        band_target: float) -> np.ndarray:
        """Evaluate public-task geometry and nominal simulated trajectories only."""
        p, c = self.planning, self.config["cost"]
        endpoints = physical[:, p.substeps - 1::p.substeps]
        q = endpoints[:, :, 1:1 + p.model.nq]
        v = endpoints[:, :, 1 + p.model.nq:1 + p.model.nq + p.model.nv]
        a, d = p.ids.slab_qpos, p.ids.slab_dof
        x, y, z = q[:, :, a], q[:, :, a + 1], q[:, :, a + 2]
        w, qx, qy, qz = np.moveaxis(q[:, :, a + 3:a + 7], -1, 0)
        r00, r01 = 1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - w * qz)
        e = p.env_config
        half = e["slab"]["half_size"]
        extent = half[0] * np.abs(r00) + half[1] * np.abs(r01)
        overhang = x + extent - e["counter"]["x_max"]
        clearance = e["counter"]["x_max"] - x - e["params"]["limits"]["com_offset_abs"] * (np.abs(r00) + np.abs(r01))
        edge_depth = np.maximum(e["safety"]["delta"] - clearance, 0)
        tip = q[:, :, p.ids.pusher_qpos]
        rear = x - extent - p.pusher_half_size[0]
        gap = np.maximum(rear - tip[:, :, 0], 0)
        alignment = tip[:, :, 1] - y
        speed2 = np.sum(v[:, :, d:d + 2] ** 2, axis=2)
        goal = c["band"] * (overhang - band_target) ** 2
        stage = (goal + c["edge"] * edge_depth ** 2
                 + c["effort"] * np.sum(candidates ** 2, axis=2)
                 + c["contact"] * gap ** 2 + c["alignment"] * alignment ** 2
                 + c["speed"] * speed2)
        fell = ((z < half[2] - e["safety"]["fall_height_drop"])
                | (x > e["counter"]["x_max"] + e["safety"]["fall_com_past_edge"]))
        terminal = goal[:, -1] + c["speed"] * speed2[:, -1]
        return np.mean(stage, axis=1) + c["terminal_multiplier"] * terminal + c["fall"] * np.any(fell, axis=1)

    def act(self, public_state: Mapping[str, Any], *, previous_command=None) -> np.ndarray:
        """Optimize once and return a bounded planar fingertip velocity in SI units."""
        start = time.perf_counter()
        if self._closed:
            raise RuntimeError("MPPI pool is closed")
        target = float(public_state["band_target"])
        if not np.isfinite(target):
            raise ValueError("band_target must be finite")
        previous = self.previous_command if previous_command is None else np.asarray(previous_command, dtype=float)
        self.planning.reset(public_state, previous_command=previous)
        mean = self._initial_plan(public_state) if self.plan is None else np.concatenate((self.plan[1:], self.plan[-1:]))
        candidates = self.sample_plans(mean, previous)
        rollout_start = time.perf_counter()
        physical, valid = self.predict(candidates)
        rollout_ms = (time.perf_counter() - rollout_start) * 1000
        with np.errstate(over="ignore", invalid="ignore"):
            costs = self.trajectory_cost(physical, candidates, target)
        costs[~valid] = np.inf
        weights = cost_weights(costs, self.config["temperature"])
        plan = np.einsum("s,shd->hd", weights, candidates)
        self.plan = limit_sequences(plan[None], previous, self.max_speed, self.max_change)[0]
        command = self.plan[0].copy()
        self.previous_command = command.copy()
        self.last_candidates = candidates
        self.last_info = {"plan_ms": (time.perf_counter() - start) * 1000,
                          "rollout_ms": rollout_ms, "valid_rollouts": int(np.sum(valid)),
                          "minimum_cost": float(np.min(costs[np.isfinite(costs)])),
                          "effective_samples": float(1 / np.sum(weights ** 2)),
                          "rollout_threads": self.config["rollout_threads"]}
        return command
