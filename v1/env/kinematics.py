"""Tip inverse kinematics for resets and scripted motion, using damped least squares.

Computes joint configurations for a desired tip position and fixed hand orientation
(hand z down, hand x along `hand_yaw`). Runtime control uses the arm QP; resets
continue to use inverse kinematics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np

from env.scene import SceneIds, start_tip_target


@dataclass(frozen=True)
class IKResult:
    """Outcome of `solve_tip_ik`."""

    q: np.ndarray          # 7 arm joint positions (rad)
    pos_err: float         # final tip position error (m)
    rot_err: float         # final orientation error angle (rad, in [0, pi])
    iters: int
    converged: bool
    limit_margin: float    # min over joints of min(q - lo, hi - q) (rad), raw joint ranges
    posture_dist: float    # ||q - q_posture|| (rad)


def hand_target_rotation(hand_yaw: float) -> np.ndarray:
    """Rotation matrix of the hand: z pointing down, x along world yaw `hand_yaw`.

    R = Rz(yaw) @ Rx(pi).
    """
    c, s = np.cos(hand_yaw), np.sin(hand_yaw)
    rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    rx_pi = np.diag([1.0, -1.0, -1.0])
    return rz @ rx_pi


def _mat_to_quat(r: np.ndarray) -> np.ndarray:
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.ascontiguousarray(r, dtype=float).reshape(9))
    return quat


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product a * b, quaternions as (w, x, y, z)."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ])


def orientation_error(r_cur: np.ndarray, r_des: np.ndarray) -> np.ndarray:
    """World-frame rotation vector e with R_des = Exp(e) R_cur; ||e|| = angle in [0, pi].

    Unlike the cross-product error (proportional to sin(angle)), this does not vanish at
    180 deg, so ||e|| is a valid convergence measure.
    """
    q_cur = _mat_to_quat(r_cur)
    q_des = _mat_to_quat(r_des)
    q_err = _quat_mul(q_des, np.array([q_cur[0], -q_cur[1], -q_cur[2], -q_cur[3]]))
    if q_err[0] < 0.0:  # shortest rotation
        q_err = -q_err
    s = float(np.linalg.norm(q_err[1:]))
    if s < 1e-12:
        return np.zeros(3)
    angle = 2.0 * np.arctan2(s, q_err[0])
    return q_err[1:] / s * angle


def joint_limit_margin(model: mujoco.MjModel, ids: SceneIds, q: np.ndarray) -> float:
    """Smallest distance of any arm joint to its limit (rad), using the raw joint ranges."""
    lo = model.jnt_range[ids.arm_joint_ids, 0]
    hi = model.jnt_range[ids.arm_joint_ids, 1]
    return float(np.min(np.minimum(q - lo, hi - q)))


def _set_arm(model: mujoco.MjModel, data: mujoco.MjData, ids: SceneIds, q: np.ndarray) -> None:
    data.qpos[ids.arm_qpos_adr] = q
    data.qpos[ids.finger_qpos_adr] = 0.0
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)


def _pose_error(
    model: mujoco.MjModel, data: mujoco.MjData, ids: SceneIds, q: np.ndarray,
    target_pos: np.ndarray, target_rot: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    _set_arm(model, data, ids, q)
    e_p = target_pos - data.site_xpos[ids.tip_site]
    e_r = orientation_error(data.site_xmat[ids.tip_site].reshape(3, 3), target_rot)
    return e_p, e_r


def solve_tip_ik(
    model: mujoco.MjModel,
    ids: SceneIds,
    target_pos: np.ndarray,
    target_rot: np.ndarray,
    q_init: np.ndarray,
    q_posture: np.ndarray,
    ik_cfg: dict[str, Any],
    scratch: mujoco.MjData | None = None,
) -> IKResult:
    """Damped-least-squares IK for the `tip` site with a null-space posture term.

    Phase 1 (`max_iters`): dq = J^T (J J^T + lambda^2 I)^-1 e + N k (q_posture - q).
    Phase 2 (`polish_iters`): the same without the posture term, which otherwise leaks
    through the damped null-space projector and leaves a small residual. Both phases clip each step
    and keep joints `limit_margin` inside their limits. Uses `scratch` (or a fresh
    MjData) so the caller's simulation state is untouched.
    """
    data = scratch if scratch is not None else mujoco.MjData(model)
    lam2 = float(ik_cfg["damping"]) ** 2
    w_rot = float(ik_cfg["rot_weight"])
    max_step = float(ik_cfg["max_step"])
    tol_pos, tol_rot = float(ik_cfg["tol_pos"]), float(ik_cfg["tol_rot"])
    margin = float(ik_cfg["limit_margin"])
    lo = model.jnt_range[ids.arm_joint_ids, 0] + margin
    hi = model.jnt_range[ids.arm_joint_ids, 1] - margin
    q_posture = np.asarray(q_posture, dtype=float)

    q = np.clip(np.asarray(q_init, dtype=float).copy(), lo, hi)
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    iters = 0
    phases = ((int(ik_cfg["max_iters"]), float(ik_cfg["posture_gain"])),
              (int(ik_cfg["polish_iters"]), 0.0))
    for n_iters, k_post in phases:
        for _ in range(n_iters):
            e_p, e_r = _pose_error(model, data, ids, q, target_pos, target_rot)
            if np.linalg.norm(e_p) < tol_pos and np.linalg.norm(e_r) < tol_rot:
                break
            mujoco.mj_jacSite(model, data, jacp, jacr, ids.tip_site)
            jac = np.vstack([jacp[:, ids.arm_dof_adr], w_rot * jacr[:, ids.arm_dof_adr]])
            err = np.concatenate([e_p, w_rot * e_r])
            jjt = jac @ jac.T + lam2 * np.eye(6)
            dq = jac.T @ np.linalg.solve(jjt, err)
            if k_post > 0.0:
                j_pinv = jac.T @ np.linalg.solve(jjt, np.eye(6))
                dq += (np.eye(len(q)) - j_pinv @ jac) @ (k_post * (q_posture - q))
            q = np.clip(q + np.clip(dq, -max_step, max_step), lo, hi)
            iters += 1

    e_p, e_r = _pose_error(model, data, ids, q, target_pos, target_rot)
    pos_err, rot_err = float(np.linalg.norm(e_p)), float(np.linalg.norm(e_r))
    return IKResult(
        q=q,
        pos_err=pos_err,
        rot_err=rot_err,
        iters=iters,
        converged=pos_err < tol_pos and rot_err < tol_rot,
        limit_margin=joint_limit_margin(model, ids, q),
        posture_dist=float(np.linalg.norm(q - q_posture)),
    )


def compute_start_q(model: mujoco.MjModel, ids: SceneIds, cfg: dict[str, Any]) -> IKResult:
    """IK for the start pose: tip `tip_gap` behind the slab's rear face, fixed orientation."""
    q_post = np.array(cfg["init"]["q_posture"], dtype=float)
    return solve_tip_ik(
        model,
        ids,
        start_tip_target(cfg),
        hand_target_rotation(float(cfg["tip"]["hand_yaw"])),
        q_init=q_post,
        q_posture=q_post,
        ik_cfg=cfg["init"]["ik"],
    )
