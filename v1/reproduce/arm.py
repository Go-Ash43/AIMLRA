"""Known-arm response and gain/dead-time fitting."""
from __future__ import annotations
from pathlib import Path
from typing import Any
import mujoco
import numpy as np
from scipy.optimize import least_squares
from env.arm_qp import ArmController, box_distance
from env.contacts import ContactScanner, OverlapMonitor, StepReport, step_with_checks
from env.kinematics import compute_start_q, hand_target_rotation, solve_tip_ik
from env.scene import REPO_ROOT, build_model, load_env_config, reset_to_start

def step_prediction(t: np.ndarray, speed: float, tau: float, delay: float = 0.0,
                    gain: float = 1.0, initial_speed: float = 0.0) -> np.ndarray:
    """Predict a first-order speed step, holding the measured initial speed before delay."""
    elapsed = np.maximum(np.asarray(t, dtype=float) - delay, 0.0)
    return initial_speed + (gain * speed - initial_speed) * (-np.expm1(-elapsed / tau))


def fit_response(t: np.ndarray, v: np.ndarray, speed: float, cfg: dict[str, Any],
                 initial_speed: float = 0.0) -> dict[str, Any]:
    """Fit continuous unity-gain and gain/dead-time models to finite, ordered samples.

    Parameter bounds and numerical tolerances come from the experiment configuration.
    R² is evaluated on every supplied sample; no transient or difficult tail is dropped.
    A constant response is invalid rather than a perfect fit.
    """
    t, v = np.asarray(t, dtype=float), np.asarray(v, dtype=float)
    if (t.ndim != 1 or v.shape != t.shape or len(t) < int(cfg["min_samples"])
            or not np.all(np.isfinite(t)) or not np.all(np.isfinite(v))
            or not np.isfinite(speed) or speed <= 0 or not np.isfinite(initial_speed)
            or np.any(t < 0) or np.any(np.diff(t) <= 0)):
        raise ValueError("lag fit requires ordered finite samples, positive speed and sufficient coverage")
    ss_tot = float(np.sum((v - v.mean()) ** 2))
    if ss_tot <= float(cfg["min_variance"]):
        raise ValueError("constant response has no identifiable lag or defined R-squared")
    tau_bounds = np.asarray(cfg["tau_bounds"], dtype=float)
    gain_bounds = np.asarray(cfg["gain_bounds"], dtype=float)
    delay_max = float(cfg["delay_max"])
    if (tau_bounds.shape != (2,) or not np.all(np.isfinite(tau_bounds))
            or not 0 < tau_bounds[0] < tau_bounds[1]
            or gain_bounds.shape != (2,) or not np.all(np.isfinite(gain_bounds))
            or not 0 < gain_bounds[0] < gain_bounds[1]
            or not np.isfinite(delay_max) or delay_max <= 0):
        raise ValueError("invalid lag fit bounds")
    tol = float(cfg["optimizer_tolerance"])

    def solve(kind: str) -> dict[str, Any]:
        richer = kind == "gain_dead_time"
        lo = [tau_bounds[0], 0.0, gain_bounds[0]] if richer else [tau_bounds[0]]
        hi = [tau_bounds[1], delay_max, gain_bounds[1]] if richer else [tau_bounds[1]]

        def unpack(p: np.ndarray) -> tuple[float, float, float]:
            return (float(p[0]), float(p[1]), float(p[2])) if richer else (float(p[0]), 0.0, 1.0)

        def residual(p: np.ndarray) -> np.ndarray:
            tau, delay, gain = unpack(p)
            return step_prediction(t, speed, tau, delay, gain, initial_speed) - v

        best = None
        # Multiple fixed starts reduce dependence on the delay's piecewise derivative.
        for tau0 in cfg["tau_initial"]:
            for delay0 in (cfg["delay_initial"] if richer else [0.0]):
                p0 = [float(tau0), float(delay0), 1.0] if richer else [float(tau0)]
                fit = least_squares(residual, p0, bounds=(lo, hi),
                                    xtol=tol, ftol=tol, gtol=tol)
                if fit.success and np.all(np.isfinite(fit.x)):
                    if best is None or float(fit.fun @ fit.fun) < float(best.fun @ best.fun):
                        best = fit
        if best is None:
            raise ValueError("lag fit optimizer did not converge")
        tau, delay, gain = unpack(best.x)
        errors = residual(best.x)
        return {"model": kind, "tau": tau, "dead_time": delay, "gain": gain,
                "r2": 1.0 - float(errors @ errors) / ss_tot,
                "rmse": float(np.sqrt(np.mean(errors ** 2))),
                "max_abs_error": float(np.max(np.abs(errors))),
                "initial_speed": float(initial_speed), "n_samples": len(t),
                "tau_at_bound": bool(np.isclose(tau, tau_bounds).any())}

    return {"first_order": solve("first_order"), "gain_dead_time": solve("gain_dead_time")}


class Rig:
    """Full scene and QP, using the unchanged per-substep collision-check loop."""

    def __init__(self, cfg: dict[str, Any], height: float | None = None) -> None:
        self.cfg = cfg
        self.model, self.ids = build_model(cfg, height)
        self.data = mujoco.MjData(self.model)
        self.monitor = OverlapMonitor.from_scene(self.model, self.ids, cfg)
        self.scanner = ContactScanner(self.model, self.ids)
        self.ctrl = ArmController(self.model, self.ids, cfg)
        self.nstep = int(cfg["sim"]["frame_skip"])
        self.dt = float(cfg["sim"]["timestep"])
        start = compute_start_q(self.model, self.ids, cfg)
        if not start.converged:
            raise ValueError("start-pose IK did not converge")
        self.q_start = start.q
        self._jac = np.zeros((3, self.model.nv))
        self._clear_records()

    def _clear_records(self) -> None:
        self.trace: dict[str, list[Any]] = {key: [] for key in (
            "t", "tip", "tipv", "finger_q", "q", "qvel_arm", "cabinet_distance",
            "sphere_clearance", "slab_pose")}
        self.infos: list[Any] = []
        self.reports: list[StepReport] = []

    def reset(self, tip_xy: np.ndarray | None = None) -> None:
        """Check reset and settling states, then begin fresh measurements."""
        q = self.q_start
        if tip_xy is not None:
            target = np.array([tip_xy[0], tip_xy[1], self.cfg["tip"]["height"]])
            result = solve_tip_ik(
                self.model, self.ids, target,
                hand_target_rotation(float(self.cfg["tip"]["hand_yaw"])), self.q_start,
                np.asarray(self.cfg["init"]["q_posture"], dtype=float), self.cfg["init"]["ik"])
            if not result.converged:
                raise ValueError(f"IK did not converge for tip {tip_xy}")
            q = result.q
        reset_to_start(self.model, self.data, self.ids, self.cfg, q)
        self.ctrl.reset(self.data)
        self.monitor.reset()
        self.monitor.update(self.model, self.data)
        minima, events = self.monitor.flush()
        initial = StepReport(self.scanner.unexpected(self.data, state_index=0), minima, events)
        if initial.link_collision:
            raise ValueError("reset starts in a terminal collision or invalid state")
        self._clear_records()
        for _ in range(round(float(self.cfg["controller_checks"]["settle_time"]) / self.ctrl.dt)):
            self.step(np.zeros(2))
        if any(r.link_collision for r in self.reports):
            raise ValueError("terminal collision during settling")
        if any(i.status != "ok" for i in self.infos):
            raise ValueError("QP failed during settling")
        self._clear_records()
        self._record(self.data, advance=False)

    def _record(self, data: mujoco.MjData, advance: bool = True) -> None:
        ids = self.ids
        if not np.all(np.isfinite(data.qpos)) or not np.all(np.isfinite(data.qvel)):
            raise ValueError("non-finite simulation state")
        mujoco.mj_comPos(self.model, data)
        mujoco.mj_jacSite(self.model, data, self._jac, None, ids.tip_site)
        cap = float(self.cfg["controller_checks"]["geometry_distmax"])
        distances = np.array([mujoco.mj_geomDistance(
            self.model, data, geom, ids.cabinet_geom, cap, None)
            for geom in ids.robot_collision_geoms])
        if not np.all(np.isfinite(distances)):
            raise ValueError("non-finite cabinet signed distance")
        sphere_distances = []
        for body, local, radius in self.ctrl.spheres:
            point = data.xpos[body] + data.xmat[body].reshape(3, 3) @ local
            distance, _ = box_distance(point, self.ctrl.box_lo, self.ctrl.box_hi)
            sphere_distances.append(distance - radius)
        values = {"t": float(data.time), "tip": data.site_xpos[ids.tip_site].copy(),
                  "tipv": self._jac @ data.qvel,
                  "finger_q": data.qpos[ids.finger_qpos_adr].copy(),
                  "q": data.qpos[ids.arm_qpos_adr].copy(),
                  "qvel_arm": data.qvel[ids.arm_dof_adr].copy(),
                  "cabinet_distance": min(float(np.min(distances)), cap),
                  "sphere_clearance": float(min(sphere_distances)),
                  "slab_pose": data.qpos[ids.slab_qpos_adr:ids.slab_qpos_adr + 7].copy()}
        for key, value in values.items():
            if not np.all(np.isfinite(value)):
                raise ValueError(f"non-finite measured {key}")
            self.trace[key].append(value)
        if advance:
            self.ctrl.substep(data)

    def step(self, u: np.ndarray) -> tuple[Any, StepReport]:
        """Advance a control interval; retain QP and latched collision evidence."""
        info = self.ctrl.step(self.data, u)
        report = step_with_checks(self.model, self.data, self.ids, self.nstep, self.monitor,
                                  on_substep=self._record, scanner=self.scanner)
        self.infos.append(info)
        self.reports.append(report)
        return info, report

    def arrays(self) -> dict[str, np.ndarray]:
        """Measured states, including the state at time zero."""
        return {key: np.asarray(values) for key, values in self.trace.items()}

    def quality(self) -> dict[str, Any]:
        """Common solver, collision, joint-bound, finger and timing evidence."""
        arrays = self.arrays()
        limits = self.model.jnt_range[self.ids.arm_joint_ids]
        margin = np.minimum(arrays["q"] - limits[:, 0], limits[:, 1] - arrays["q"])
        return {"link_collision_steps": sum(r.link_collision for r in self.reports),
                "solver_fallback_steps": sum(i.status != "ok" for i in self.infos),
                "max_slack_arm": float(max(i.slack_arm for i in self.infos)),
                "min_joint_limit_margin": float(np.min(margin)),
                "max_actual_joint_speed": np.max(np.abs(arrays["qvel_arm"]), axis=0).tolist(),
                "min_geom_distance": float(np.min(arrays["cabinet_distance"])),
                "min_sphere_clearance": float(np.min(arrays["sphere_clearance"])),
                "finger_opening_max": float(np.max(np.abs(arrays["finger_q"]))),
                "qp_ms_median": float(np.median([i.solve_ms for i in self.infos]))}


def step_response(rig: Rig, speed: float, fit: bool) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Measure full rise and stop; fit only designated calibration speeds."""
    cfg = rig.cfg["controller_checks"]
    rig.reset(np.asarray(cfg["free_start_xy"], dtype=float))
    start = rig.arrays()
    t_start, p0 = float(start["t"][0]), start["tip"][0]
    duration = float(cfg["step_duration"])
    for _ in range(round(duration / rig.ctrl.dt)):
        rig.step(np.array([speed, 0.0]))
    rise = rig.arrays()
    rise_t = rise["t"] - t_start
    model_fits = fit_response(rise_t, rise["tipv"][:, 0], speed, cfg["lag_fit"],
                              float(rise["tipv"][0, 0])) if fit else None
    ideal = p0[:2] + np.column_stack([speed * rise_t, np.zeros(len(rise_t))])
    stop_x = float(rise["tip"][-1, 0])
    stop_speed = float(rise["tipv"][-1, 0])
    stop_index = len(rise_t) - 1
    for _ in range(round(float(cfg["stop_duration"]) / rig.ctrl.dt)):
        rig.step(np.zeros(2))
    arrays = rig.arrays()
    arrays["t"] -= t_start
    extra = float(max(0.0, np.max(arrays["tip"][stop_index:, 0] - stop_x)))
    result = {"speed": speed, "fits": model_fits,
              "max_track_error": float(np.max(np.linalg.norm(rise["tip"][:, :2] - ideal, axis=1))),
              "max_height_error": float(np.max(np.abs(arrays["tip"][:, 2] - rig.ctrl.z_des))),
              "rise_samples": len(rise_t), "stop_start_speed": stop_speed,
              "stop_extra_travel": extra,
              "stop_time_equivalent": extra / stop_speed if stop_speed > 0 else None,
              "lag_distance": float(speed * duration - (rise["tip"][-1, 0] - p0[0])),
              **rig.quality()}
    return result, arrays


def push_test(rig: Rig, speed: float, duration: float) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Measure push height and finger drift at every physics step, including time zero."""
    rig.reset()
    x0 = float(rig.data.qpos[rig.ids.slab_qpos_adr])
    for _ in range(round(duration / rig.ctrl.dt)):
        rig.step(np.array([speed, 0.0]))
    arrays = rig.arrays()
    errors = arrays["tip"][:, 2] - rig.ctrl.z_des
    gaps = [value for report in rig.reports for key, value in report.overlap_minima.items()
            if "counter" in key]
    if not gaps or not np.all(np.isfinite(gaps)):
        raise ValueError("missing or non-finite finger-counter gap")
    return {"speed": speed, "slab_displacement": float(rig.data.qpos[rig.ids.slab_qpos_adr]) - x0,
            "max_abs_height_error": float(np.max(np.abs(errors))),
            "min_height_error": float(np.min(errors)), "max_height_error": float(np.max(errors)),
            "min_finger_counter_gap": float(min(gaps)), **rig.quality()}, arrays


def cabinet_drive(cfg: dict[str, Any], height: float) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Drive toward the cabinet with signed-distance checks at every physics substep."""
    rig = Rig(cfg, height)
    rig.reset()
    tests = cfg["controller_checks"]
    for _ in range(round(float(tests["cabinet_drive_duration"]) / rig.ctrl.dt)):
        rig.step(np.array([-float(tests["cabinet_drive_speed"]), 0.0]))
    return {"height": height, "tip_x_end": float(rig.data.site_xpos[rig.ids.tip_site][0]),
            **rig.quality()}, rig.arrays()


def validation_predictions(calibration: list[dict[str, Any]], validation: list[dict[str, Any]],
                           traces: dict[str, np.ndarray], family: str) -> list[dict[str, Any]]:
    """Predict new speed responses by parameter interpolation, without validation fitting."""
    speeds = [s["speed"] for s in calibration]
    rows = []
    for sample in validation:
        speed = sample["speed"]
        prefix = f"validate_{speed}"
        n = sample["rise_samples"]
        t, v = traces[prefix + "_t"][:n], traces[prefix + "_tipv"][:n, 0]
        params = {key: float(np.interp(speed, speeds, [s["fits"][family][key] for s in calibration]))
                  for key in ("tau", "dead_time", "gain")}
        pred = step_prediction(t, speed, params["tau"], params["dead_time"], params["gain"], float(v[0]))
        total = float(np.sum((v - v.mean()) ** 2))
        r2 = 1.0 - float(np.sum((v - pred) ** 2)) / total if total > 0 else None
        rows.append({"speed": speed, "predicted_parameters": params, "r2": r2,
                     "max_abs_error": float(np.max(np.abs(v - pred)))})
    return rows


