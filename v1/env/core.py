"""Shared simulation, perception, task and action semantics for every adapter.

Controllers receive observed_state() only. true_info() and physical snapshots are
environment/evaluator interfaces; actual object parameters require oracle=True.
The checked physics loop and timestamped measurement cadence are never bypassed.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np

from env.arm_qp import ArmController, ObjectConstraint
from env.contact_detector import DelayedContactDetector
from env.contacts import (ContactScanner, OverlapMonitor, StepReport, classify_contacts,
                          step_with_checks)
from env.episodes import EpisodeSampler, scene_config
from env.reset import reset_configuration
from env.params import NominalParams, SlabParams, apply_params
from env.perception import PoseFilter, PoseSensor, fingertip_slab_gap
from env.safety import (edge_geometry, fall_detected, finite_vector, h_coast, h_dist,
                        load_coast_parameters, reference_friction)
from env.scene import REPO_ROOT, build_model, load_env_config, reset_to_start


@dataclass(frozen=True)
class CoreTransition:
    """One control interval's public state and task outcome."""

    state: dict[str, Any]
    reward: float
    terminated: bool
    truncated: bool
    info: dict[str, Any]


class EdgeSlideCore:
    """One authoritative full-arm simulator, independent of Gym or any policy."""

    def __init__(self, cfg: dict[str, Any] | None = None) -> None:
        self.cfg = copy.deepcopy(load_env_config() if cfg is None else cfg)
        self.task = self.cfg["task"]
        self.dt = float(self.cfg["sim"]["timestep"])
        self.nsub = int(self.cfg["sim"]["frame_skip"])
        self.control_dt = self.dt * self.nsub
        self.coast = load_coast_parameters(self.cfg)
        self.sampler = EpisodeSampler(self.cfg)
        p = self.cfg["perception"]
        if p["contact_method"] != "robot_motion_delayed" or not p["update_every_physics_step"]:
            raise ValueError("core requires the selected physics-rate perception contract")
        calibration = json.loads((REPO_ROOT / p["contact_calibration"]).read_text())
        self.detector = DelayedContactDetector(calibration["public_robot_config"],
                                               float(calibration["innovation_norm_threshold"]),
                                               calibration.get("geometry_rule"))
        if not np.isclose(self.detector.predictor.dt, self.dt, rtol=0, atol=1e-12):
            raise ValueError("contact calibration and core physics cadences differ")
        self._models: dict[float, tuple[Any, Any, Any]] = {}
        self._ready = False
        self.last_record: dict[str, Any] = {}

    def _select_model(self, height: float) -> None:
        if height not in self._models:
            model, ids = build_model(self.cfg, height)
            self._models[height] = model, ids, NominalParams.capture(model, ids)
        self.model, self.ids, self.nominal = self._models[height]
        self.data = mujoco.MjData(self.model)
        self.arm = ArmController(self.model, self.ids, self.cfg)
        self.monitor = OverlapMonitor.from_scene(self.model, self.ids, self.cfg)
        self.scanner = ContactScanner(self.model, self.ids)
        self._jac = np.zeros((3, self.model.nv))

    def _true_pose(self) -> np.ndarray:
        rotation = self.data.xmat[self.ids.slab_body].reshape(3, 3)
        xy = self.data.xpos[self.ids.slab_body, :2]
        return np.r_[xy, np.arctan2(rotation[1, 0], rotation[0, 0])]

    def _tip_velocity(self) -> np.ndarray:
        mujoco.mj_jacSite(self.model, self.data, self._jac, None, self.ids.tip_site)
        return self._jac @ self.data.qvel

    def _measure(self, data: Any, advance: bool = True) -> None:
        if not np.all(np.isfinite(np.r_[data.qpos, data.qvel, data.ctrl])):
            raise ValueError("non-finite simulation state")
        # Save the command that produced this state before advancing the servo ramp.
        applied = data.ctrl[self.ids.arm_actuator_ids].copy()
        mujoco.mj_comPos(self.model, data)
        self.estimator.update(self.sensor.observe(self._true_pose()))
        robot_observation = np.zeros(34)
        robot_observation[6:9] = data.site_xpos[self.ids.tip_site]
        robot_observation[12:19] = data.qpos[self.ids.arm_qpos_adr]
        robot_observation[26:33] = applied
        measurement = self.detector.update(float(data.time), robot_observation,
                                           data.qpos[self.ids.finger_qpos_adr])
        if measurement is not None:
            self._contact = measurement
        distances = np.array([mujoco.mj_geomDistance(self.model, data, geom,
                              self.ids.cabinet_geom, self.task["clearance_query_cap"], None)
                              for geom in self.ids.robot_collision_geoms])
        if not np.all(np.isfinite(distances)):
            raise ValueError("non-finite cabinet geometry")
        self._clearance = float(min(np.min(distances), self.task["clearance_query_cap"]))
        self._interval_clearance = min(self._interval_clearance, self._clearance)
        s = self.cfg["safety"]
        self._fall |= fall_detected(data.xipos[self.ids.slab_body],
                                   self.cfg["slab"]["half_size"][2], self.cfg["counter"]["x_max"],
                                   s["fall_height_drop"], s["fall_com_past_edge"])
        if advance:
            self.arm.substep(data)

    def reset(self, seed: int = 0, split: str = "train",
              episode: dict[str, Any] | None = None) -> dict[str, Any]:
        """Apply environment-only parameters, check reset/settling, start public state."""
        self._ready = False
        self.episode = copy.deepcopy(self.sampler.make_episode(seed, split) if episode is None else episode)
        e = self.episode
        finite_vector(e["slab_start_pose"], 3, "episode start")
        self._select_model(float(e["cabinet_height"]))
        cfg = scene_config(e, self.cfg)
        params = SlabParams(float(e["mu"]), float(e["mass"]), tuple(e["com_offset"]))
        apply_params(self.model, self.ids, self.nominal, params, self.cfg["params"]["limits"])
        start_q, self.reset_audit = reset_configuration(self.model, self.ids, cfg)
        reset_to_start(self.model, self.data, self.ids, cfg, start_q)
        self.arm.q_posture = start_q.copy()
        self.arm.reset(self.data)
        self.monitor.reset()
        self.monitor.update(self.model, self.data)
        minima, events = self.monitor.flush()
        initial = StepReport(self.scanner.unexpected(self.data, 0), minima, events)
        if initial.link_collision:
            raise ValueError("reset collision or invalid overlap")
        self.sensor = PoseSensor(self.cfg["perception"], np.random.default_rng(e["perception_seed"]))
        self.estimator = PoseFilter(self.cfg["perception"], self.dt)
        self.detector.reset()
        self._contact = None
        self._fall = False
        self._interval_clearance = float("inf")
        self._measure(self.data, advance=False)
        origin_before = self._true_pose()[:2].copy()
        if self._clearance < self.sampler.design["start_cabinet_clearance"]:
            raise ValueError("start cabinet clearance below episode requirement")
        for _ in range(round(self.task["settle_time"] / self.control_dt)):
            info = self.arm.step(self.data, np.zeros(2))
            report = step_with_checks(self.model, self.data, self.ids, self.nsub,
                                      self.monitor, self._measure, self.scanner)
            if report.link_collision or self._fall or info.status != "ok":
                raise ValueError("invalid state during reset settling")
        displacement = float(np.linalg.norm(self._true_pose()[:2] - origin_before))
        slab_speed = float(np.linalg.norm(self.true_info()["velocity"][:2]))
        if (displacement > self.task["reset_slab_displacement_max"]
                or slab_speed > self.task["reset_slab_speed_max"]):
            raise ValueError("reset settling moved the slab beyond its declared start tolerance")
        self.reset_audit.update(slab_displacement=displacement, slab_speed=slab_speed)
        self._t0 = float(self.data.time)
        self._step = 0
        self._done = False
        self._success_time = 0.0
        self._previous_command = np.zeros(2)
        self._had_contact = False
        self._contact_steps = 0
        self._previous_true_contact = False
        self._last_slack_flag = False
        self.last_record = {}
        self._ready = True
        return self.observed_state()

    def observed_state(self) -> dict[str, Any]:
        """Return copies of noisy object state and known robot geometry only."""
        if not self._ready:
            raise RuntimeError("reset the core first")
        estimate = self.estimator.estimate()
        geometry = edge_geometry(estimate.pose, self.cfg["slab"]["half_size"][:2],
                                 self.cfg["counter"]["x_max"], self.cfg["params"]["limits"]["com_offset_abs"])
        contact = self._contact
        return {"pose": estimate.pose, "velocity": estimate.velocity,
                "tip_pos": self.data.site_xpos[self.ids.tip_site].copy(),
                "tip_vel": self._tip_velocity().copy(), "q": self.data.qpos[self.ids.arm_qpos_adr].copy(),
                "cabinet_height": float(self.ids.cabinet_height), **geometry,
                "min_link_clearance": self._clearance, "slack_flag": self._last_slack_flag,
                "contact": None if contact is None else contact.contact,
                "contact_source_time": None if contact is None else contact.source_time - self._t0,
                "contact_age": None if contact is None else float(self.data.time - contact.source_time),
                "t": float(self.data.time - self._t0), "band_target": float(self.episode["band_target"])}

    def true_info(self, oracle: bool = False) -> dict[str, Any]:
        """Evaluator truth; actual object physics appear only behind oracle=True."""
        mujoco.mj_comPos(self.model, self.data)
        pose = self._true_pose()
        geometry = edge_geometry(pose, self.cfg["slab"]["half_size"][:2], self.cfg["counter"]["x_max"], 0)
        velocity = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY,
                                self.ids.slab_body, velocity, 0)
        com = self.data.xipos[self.ids.slab_body].copy()
        info = {"pose": pose, "velocity": np.r_[velocity[3:5], velocity[2]],
                "actual_com": com, "d": float(self.cfg["counter"]["x_max"] - com[0]),
                "overhang": geometry["overhang"], "contact": any(
                    row.kind == "finger_slab" for row in classify_contacts(self.model, self.data, self.ids))}
        if oracle:
            info["mu_eff"] = reference_friction(self.episode["mu"], REPO_ROOT / self.cfg["params"]["mu_eff_map"])
            info["mu"] = self.episode["mu"]
            info["mass"] = self.episode["mass"]
            info["com_offset"] = list(self.episode["com_offset"])
        return info

    def _cap_velocity(self, command: np.ndarray) -> np.ndarray:
        command = finite_vector(command, 2, "velocity command")
        norm = float(np.linalg.norm(command))
        return command * min(1.0, self.task["max_tip_speed"] / max(norm, np.finfo(float).tiny))

    def limit_command(self, command: np.ndarray) -> np.ndarray:
        """Pure nominal rate limit; filters may override it for an urgent safety action."""
        desired = self._cap_velocity(command)
        difference = desired - self._previous_command
        magnitude = float(np.linalg.norm(difference))
        allowance = self.task["max_acceleration"] * self.control_dt
        return self._previous_command + difference * min(1.0, allowance / max(magnitude, np.finfo(float).tiny))

    def _contact_gap(self, state: dict[str, Any]) -> float:
        xgap = fingertip_slab_gap(state["tip_pos"][:2], state["pose"],
                                  self.cfg["slab"]["half_size"][:2],
                                  self.cfg["fingers"]["distal_box"]["half_size"][0])
        return float(np.hypot(max(xgap, 0.0), state["tip_pos"][1] - state["pose"][1]))

    def step(self, u_nominal: np.ndarray, u_applied: np.ndarray | None = None,
             object_constraint: ObjectConstraint | None = None,
             mu_hat: float | None = None, mu_post_std: float = 0.0,
             controller_id: str = "unspecified", plan_ms: float = 0.0) -> CoreTransition:
        """Advance the checked physics loop once, preserving safe-filter overrides."""
        if not self._ready or self._done:
            raise RuntimeError("reset before stepping a new or finished episode")
        nominal = finite_vector(u_nominal, 2, "nominal command")
        limited = self.limit_command(nominal)
        applied = limited if u_applied is None else finite_vector(u_applied, 2, "applied command")
        if np.linalg.norm(applied) > self.task["max_tip_speed"] + 1e-12:
            raise ValueError("filtered command exceeds the common velocity limit")
        mu_hat = float(self.task["nominal_mu"] if mu_hat is None else mu_hat)
        if not np.all(np.isfinite([mu_hat, mu_post_std, plan_ms])) or mu_hat <= 0 or min(mu_post_std, plan_ms) < 0:
            raise ValueError("invalid controller estimates or timing")
        before = self.observed_state()
        self._interval_clearance = float("inf")
        qp = self.arm.step(self.data, applied, object_constraint)
        report = step_with_checks(self.model, self.data, self.ids, self.nsub, self.monitor,
                                  self._measure, self.scanner)
        self._step += 1
        self._previous_command = limited.copy()
        r = self.task["reward"]
        self._last_slack_flag = max(qp.slack_arm, qp.slack_obj) > r["slack_flag_threshold"] or qp.status != "ok"
        after = self.observed_state()
        truth = self.true_info()
        speed = float(np.linalg.norm(truth["velocity"][:2]))
        inside = self.episode["band"][0] <= truth["overhang"] <= self.episode["band"][1]
        self._success_time = self._success_time + self.control_dt if inside and speed < self.task["success_speed"] else 0.0
        success = self._success_time + 1e-12 >= self.task["success_hold_time"]
        event = ("link_collision" if report.link_collision else "fall" if self._fall else
                 "success" if success else "timeout" if self._step >= self.task["max_steps"] else "none")
        terminated = event in ("link_collision", "fall", "success")
        truncated = event == "timeout"
        success = event == "success"
        phi_before = -abs(before["overhang"] - before["band_target"])
        phi_after = 0.0 if terminated else -abs(after["overhang"] - after["band_target"])
        reward = r["progress"] * (r["gamma"] * phi_after - phi_before) - r["step"]
        reward += r.get("band_distance", 0.0) * phi_after
        reward -= r["edge_depth"] * max(r["soft_distance"] - after["d"], 0.0)
        reward -= r["qp_intervention"] * float(self._last_slack_flag)
        if not self._had_contact:
            reward += r["contact_progress"] * (self._contact_gap(before) - self._contact_gap(after))
            if after["contact"] is True:
                reward += r["first_contact"]
        self._had_contact |= after["contact"] is True
        self._contact_steps += int(after["contact"] is True)
        reward += r["success"] * success - r["fall"] * self._fall - r["collision"] * report.link_collision
        release = self._previous_true_contact and not truth["contact"]
        self._previous_true_contact = truth["contact"]
        record_event = "release" if release and event == "none" else event
        self._done = terminated or truncated
        info = {"event": event, "is_success": success, "fell": self._fall,
                "link_collision": report.link_collision, "contact_inferred": after["contact"],
                "contact_source_time": after["contact_source_time"], "contact_age": after["contact_age"],
                "contact_fraction": self._contact_steps / self._step, "had_contact": self._had_contact,
                "qp_status": qp.status}
        self.last_record = {"episode_id": f"{self.episode['split']}:{self.episode['seed']}",
            "step": self._step, "t": after["t"], "controller_id": controller_id,
            "slab_pose_true": truth["pose"], "slab_vel_true": truth["velocity"],
            "slab_pose_est": after["pose"], "slab_vel_est": after["velocity"],
            "tip_pos": after["tip_pos"], "tip_vel": after["tip_vel"], "q": after["q"],
            "u_nominal": nominal.copy(), "u_rate_limited": limited.copy(), "u_applied": applied.copy(),
            "d_true": truth["d"], "overhang_true": truth["overhang"],
            "h_dist": h_dist(after["d"], self.cfg["safety"]["delta"]),
            "h_coast": h_coast(after["d"], self.cfg["safety"]["delta"], after["velocity"][:2], mu_hat, self.coast),
            "contact_true": truth["contact"], "contact_inferred": after["contact"],
            "contact_source_time": after["contact_source_time"], "contact_age": after["contact_age"],
            "qp_slack_obj": qp.slack_obj, "qp_slack_arm": qp.slack_arm, "qp_status": qp.status,
            "filter_intervened": bool(u_applied is not None and not np.allclose(applied, limited, rtol=0, atol=1e-12)),
            "mu_hat": mu_hat, "mu_post_std": mu_post_std, "min_link_clearance": self._interval_clearance,
            "plan_ms": plan_ms, "qp_ms": qp.solve_ms, "event": record_event}
        return CoreTransition(after, float(reward), terminated, truncated, info)

    def get_state(self) -> dict[str, Any]:
        """Internal physical snapshot for reproducibility; never pass to a controller."""
        if not self._ready:
            raise RuntimeError("reset before taking a snapshot")
        spec = mujoco.mjtState.mjSTATE_INTEGRATION
        physical = np.empty(mujoco.mj_stateSize(self.model, spec))
        mujoco.mj_getState(self.model, self.data, physical, spec)
        counters = {key: copy.deepcopy(getattr(self, key)) for key in (
            "_t0", "_step", "_done", "_success_time", "_previous_command", "_had_contact",
            "_contact_steps", "_previous_true_contact", "_last_slack_flag", "_fall", "_clearance",
            "_interval_clearance", "_contact", "last_record")}
        return {"episode": copy.deepcopy(self.episode), "physical": physical,
                "data": copy.copy(self.data), "counters": counters,
                "rng": copy.deepcopy(self.sensor.rng.bit_generator.state),
                "filter_state": self.estimator.state.copy(), "filter_covariance": self.estimator.P.copy(),
                "detector_history": copy.deepcopy(self.detector.predictor.history),
                "detector_time": self.detector.previous_time,
                "detector_geometry": copy.deepcopy(self.detector.geometry),
                "arm": {key: copy.deepcopy(getattr(self.arm, key)) for key in
                        ("q_target", "q_posture", "_q_from", "_ff", "_k", "_initialized")}}

    def set_state(self, snapshot: dict[str, Any]) -> None:
        """Restore an in-process snapshot, including MuJoCo's derived workspaces.

        A fresh forward pass would recompute bias/constraint workspaces that the
        shipping post-step refresh intentionally leaves untouched. Copying MjData
        preserves exactly the state seen by the next QP and integrator.
        """
        self.reset(episode=snapshot["episode"])
        self.data = copy.copy(snapshot["data"])
        self.sensor.rng.bit_generator.state = copy.deepcopy(snapshot["rng"])
        self.estimator.state = snapshot["filter_state"].copy()
        self.estimator.P = snapshot["filter_covariance"].copy()
        self.detector.predictor.history = copy.deepcopy(snapshot["detector_history"])
        self.detector.previous_time = snapshot["detector_time"]
        self.detector.geometry = copy.deepcopy(snapshot["detector_geometry"])
        for key, value in snapshot["arm"].items():
            setattr(self.arm, key, copy.deepcopy(value))
        for key, value in snapshot["counters"].items():
            setattr(self, key, copy.deepcopy(value))
