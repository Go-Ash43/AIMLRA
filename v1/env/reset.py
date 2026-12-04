"""Static reset IK constrained by the same cabinet spheres used by the arm QP."""

from __future__ import annotations

from typing import Any

import mujoco
import numpy as np
from scipy.optimize import minimize

from env.arm_qp import ArmController, box_distance
from env.contacts import ContactScanner, OverlapMonitor, StepReport
from env.kinematics import (hand_target_rotation, joint_limit_margin, orientation_error,
                            solve_tip_ik)
from env.scene import reset_to_start, start_tip_target


def reset_configuration(model: Any, ids: Any, cfg: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
    """Find fixed-tip IK with feasible cabinet spheres; never change object geometry.

    Ordinary IK is retained when it is feasible. Otherwise SLSQP searches the arm's
    redundant posture while enforcing the six task coordinates and sphere margins.
    Every returned pose also passes actual contact/overlap and joint-margin checks.
    """
    data = mujoco.MjData(model)
    arm = ArmController(model, ids, cfg)
    monitor = OverlapMonitor.from_scene(model, ids, cfg)
    scanner = ContactScanner(model, ids)
    target = start_tip_target(cfg)
    rotation = hand_target_rotation(cfg["tip"]["hand_yaw"])
    posture = np.asarray(cfg["init"]["q_posture"], dtype=float)
    min_joint = cfg["init"]["ik"]["min_limit_margin"]
    settings = cfg["task"]["reset_optimizer"]
    required = float(cfg["arm_qp"]["cabinet_margin"])

    def synchronize(q):
        data.qpos[ids.arm_qpos_adr] = q
        data.qpos[ids.finger_qpos_adr] = 0
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)

    def task_error(q):
        synchronize(q)
        return np.r_[data.site_xpos[ids.tip_site] - target,
                     orientation_error(data.site_xmat[ids.tip_site].reshape(3, 3), rotation)]

    def margins(q):
        synchronize(q)
        return np.array([box_distance(data.xpos[body] + data.xmat[body].reshape(3, 3) @ local,
                                      arm.box_lo, arm.box_hi)[0] - radius - required
                         for body, local, radius in arm.spheres])

    def validate(q):
        if not np.all(np.isfinite(q)):
            return False
        error = task_error(q)
        if (np.linalg.norm(error[:3]) >= cfg["init"]["ik"]["tol_pos"]
                or np.linalg.norm(error[3:]) >= cfg["init"]["ik"]["tol_rot"]
                or joint_limit_margin(model, ids, q) < min_joint
                or np.min(margins(q)) < -settings["clearance_tolerance"]):
            return False
        reset_to_start(model, data, ids, cfg, q)
        monitor.reset()
        monitor.update(model, data)
        minima, events = monitor.flush()
        return not StepReport(scanner.unexpected(data, 0), minima, events).link_collision

    bounds = list(zip(model.jnt_range[ids.arm_joint_ids, 0] + min_joint,
                      model.jnt_range[ids.arm_joint_ids, 1] - min_joint))
    attempts = []
    for swivel in cfg["task"]["reset_posture_j3"]:
        seed = posture.copy()
        seed[2] = swivel
        ik = solve_tip_ik(model, ids, target, rotation, seed, seed, cfg["init"]["ik"])
        if validate(ik.q):
            return ik.q, {"method": "ordinary_ik", "attempts": attempts,
                          "min_sphere_clearance": float(np.min(margins(ik.q)) + required)}
        optimized = minimize(lambda q: float(np.sum((q - ik.q)**2) / 2), ik.q,
                             method="SLSQP", bounds=bounds,
                             constraints=[{"type": "eq", "fun": task_error},
                                          {"type": "ineq", "fun": margins}],
                             options={"maxiter": settings["max_iterations"],
                                      "ftol": settings["tolerance"]})
        valid = validate(optimized.x)
        attempts.append({"seed_j3": swivel, "solver_success": bool(optimized.success),
                         "valid": valid, "message": str(optimized.message),
                         "min_sphere_clearance": float(np.min(margins(optimized.x)) + required)})
        if valid:
            return optimized.x.copy(), {"method": "constrained_ik", "attempts": attempts,
                                       "min_sphere_clearance": attempts[-1]["min_sphere_clearance"]}
    raise ValueError(f"no cabinet-feasible reset configuration: {attempts}")
