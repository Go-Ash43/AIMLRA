"""Arm controller: a joint-velocity QP with cabinet barriers, integrated into servo targets.

Each control step (25 Hz) the QP maps a commanded planar tip velocity u to joint velocities:

    minimise   w_xy ||J_xy qd - u||^2
             + w_z  (J_z qd - k_z (z_des - z))^2            tip height
             + w_rot ||J_rot qd - k_rot e_rot||^2           hand orientation and fixed yaw
             + w_post ||qd - k_post (q_posture - q)||^2     posture
             + w_obj s_obj^2 + w_arm s_arm^2                slacks
    subject to grad h_i J_i qd + s_arm >= -alpha h_i        link spheres vs the cabinet underside
               n^T J_xy qd - s_obj <= bound                 optional object constraint (filters)
               joint velocity limits and joint position limits (as velocity bounds)
               s_obj >= 0, s_arm >= 0

The cabinet rows are hard in effect (w_arm >> w_obj >> task weights); the arm slack exists only so
the QP always has a solution, and any positive value is logged. Variables: 7 joint velocities and
the two slacks. Solver: quadprog (dense active set; exact on this size).

The joint velocities are integrated into position targets for the Panda's servos. Two feedforward
terms are added to the servo command so the PD servos track the target: the bias force (gravity)
divided by the servo stiffness, and the servo's own damping ratio times the target velocity. Both
are control-side only; the model is unchanged. Within a control step the target ramps linearly
(`ArmController.substep`, called after every physics step), so the servos see a smooth reference.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import mujoco
import numpy as np
import quadprog

from env.kinematics import hand_target_rotation, orientation_error
from env.scene import SceneIds

N_ARM = 7
N_VAR = N_ARM + 2          # joint velocities, object slack, arm slack
I_OBJ, I_ARM = N_ARM, N_ARM + 1


@dataclass
class ObjectConstraint:
    """Linear inequality n^T (tip planar velocity) <= bound, softened by the object slack."""

    normal: np.ndarray     # (2,) unit vector in the plane
    bound: float           # m/s


@dataclass
class ArmStepInfo:
    """What the QP did in one control step (fields of the shared per-step log)."""

    qd: np.ndarray                      # (7,) solved joint velocities
    tip_vel_cmd: np.ndarray             # (2,) planar tip velocity the solution produces (J_xy qd)
    slack_obj: float = 0.0
    slack_arm: float = 0.0
    status: str = "ok"                  # ok | fallback (barriers not enforced; residual slacks reported)
    min_link_clearance: float = float("inf")   # m, smallest sphere-to-cabinet distance (after radius)
    solve_ms: float = 0.0
    n_active_cabinet: int = 0
    extra: dict[str, Any] = field(default_factory=dict)


def box_distance(p: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> tuple[float, np.ndarray]:
    """Distance from point `p` to the axis-aligned box [lo, hi] and its gradient w.r.t. p.

    Outside: Euclidean distance (> 0). Inside: minus the depth to the nearest face (< 0).
    """
    p, lo, hi = (np.asarray(value, dtype=float) for value in (p, lo, hi))
    if any(value.shape != (3,) or not np.all(np.isfinite(value)) for value in (p, lo, hi)) or np.any(lo >= hi):
        raise ValueError("box distance requires a finite point and a nondegenerate box")
    q = np.maximum(lo - p, 0.0) - np.maximum(p - hi, 0.0)      # vector from p to the box (outside part)
    d_out = float(np.linalg.norm(q))
    if d_out > 0.0:
        return d_out, -q / d_out
    depth = np.minimum(p - lo, hi - p)                          # all >= 0 inside
    i = int(np.argmin(depth))
    grad = np.zeros(3)
    grad[i] = -1.0 if (p[i] - lo[i]) < (hi[i] - p[i]) else 1.0
    return -float(depth[i]), grad


class ArmController:
    """Joint-velocity QP + target integration for one compiled scene."""

    def __init__(self, model: mujoco.MjModel, ids: SceneIds, cfg: dict[str, Any]) -> None:
        self.model, self.ids = model, ids
        c = cfg["arm_qp"]
        self.c = c
        self.dt = float(cfg["sim"]["timestep"]) * int(cfg["sim"]["frame_skip"])
        self.z_des = float(cfg["tip"]["height"])
        self.rot_des = hand_target_rotation(float(cfg["tip"]["hand_yaw"]))
        self.q_posture = np.asarray(cfg["init"]["q_posture"], dtype=float)
        rng = model.jnt_range[ids.arm_joint_ids]
        self.q_lo = rng[:, 0] + float(c["joint_margin"])
        self.q_hi = rng[:, 1] - float(c["joint_margin"])
        self.qd_max = np.asarray(c["joint_vel_max"], dtype=float)
        cab = cfg["cabinet"]
        # Cabinet box (the underside is its lower face); the top is far above the workspace.
        self.box_lo = np.array([cab["wall_x"], -cab["y_half"], ids.cabinet_height])
        self.box_hi = np.array([cab["front_x"], cab["y_half"], ids.cabinet_height + cab["thickness"]])
        self.spheres = [(model.body(s["body"]).id, np.asarray(s["pos"], dtype=float), float(s["radius"]))
                        for s in c["spheres"]]
        # Servo gains (affine position actuators: force = kp (ctrl - q) - kd qd).
        act = ids.arm_actuator_ids
        self.kp = model.actuator_gainprm[act, 0].copy()
        self.kd = -model.actuator_biasprm[act, 2].copy()
        self.ctrl_lo = model.actuator_ctrlrange[act, 0].copy()
        self.ctrl_hi = model.actuator_ctrlrange[act, 1].copy()
        self.nsub = int(cfg["sim"]["frame_skip"])
        self.q_target = np.zeros(N_ARM)
        self._q_from = np.zeros(N_ARM)
        self._ff = np.zeros(N_ARM)
        self._k = self.nsub
        self._jacp = np.zeros((3, model.nv))
        self._jacr = np.zeros((3, model.nv))
        self._initialized = False

    # ------------------------------------------------------------------ state

    def reset(self, data: mujoco.MjData) -> None:
        """Start integrating from the current joint positions."""
        if not np.all(np.isfinite(data.qpos[self.ids.arm_qpos_adr])):
            raise ValueError("cannot reset arm controller from non-finite positions")
        self.q_target = data.qpos[self.ids.arm_qpos_adr].copy()
        self._q_from = self.q_target.copy()
        self._ff = np.zeros(N_ARM)
        self._k = self.nsub
        self._initialized = True

    def substep(self, data: mujoco.MjData) -> None:
        """Write the servo command for the next physics step (call once after every physics step).

        The target ramps linearly from the previous control step's target to the new one over
        `frame_skip` physics steps, then holds.
        """
        self._k = min(self._k + 1, self.nsub)
        q = self._q_from + (self.q_target - self._q_from) * (self._k / self.nsub)
        data.ctrl[self.ids.arm_actuator_ids] = np.clip(q + self._ff, self.ctrl_lo, self.ctrl_hi)

    # ------------------------------------------------------------------ pieces

    def sphere_states(self, data: mujoco.MjData) -> list[tuple[float, np.ndarray, np.ndarray]]:
        """(h, grad, J) per link sphere: h = distance to the cabinet box minus radius."""
        out = []
        dof = self.ids.arm_dof_adr
        for body, local, radius in self.spheres:
            p = data.xpos[body] + data.xmat[body].reshape(3, 3) @ local
            dist, grad = box_distance(p, self.box_lo, self.box_hi)
            mujoco.mj_jac(self.model, data, self._jacp, None, p, body)
            out.append((dist - radius, grad, self._jacp[:, dof].copy()))
        return out

    def min_link_clearance(self, data: mujoco.MjData) -> float:
        """Smallest sphere-to-cabinet distance (after radius) at the current kinematics."""
        return min(h for h, _, _ in self.sphere_states(data))

    def _solve(self, G: np.ndarray, a: np.ndarray, C: np.ndarray, b: np.ndarray) -> np.ndarray | None:
        try:
            x = quadprog.solve_qp(G, a, C.T, b, 0)[0]
        except ValueError:
            return None
        tolerance = float(self.c["solver_constraint_tol"])
        return x if (np.all(np.isfinite(x)) and np.all(C @ x >= b - tolerance)) else None

    # ------------------------------------------------------------------ control step

    def step(self, data: mujoco.MjData, u: np.ndarray, obj: ObjectConstraint | None = None) -> ArmStepInfo:
        """Solve the QP for planar tip command `u` (m/s) at the current state and write `data.ctrl`.

        `data` must have kinematics for its current qpos (true after `step_with_checks` and after
        `reset_to_start`). Returns the step info; the arm servo targets are updated in place.
        """
        if not self._initialized:
            raise RuntimeError("reset the arm controller before stepping")
        u = np.asarray(u, dtype=float)
        if u.shape != (2,) or not np.all(np.isfinite(u)):
            raise ValueError("planar command must contain two finite values")
        if not np.all(np.isfinite(data.qpos)) or not np.all(np.isfinite(data.qvel)):
            raise ValueError("non-finite simulation state")
        if obj is not None:
            normal = np.asarray(obj.normal, dtype=float)
            if (normal.shape != (2,) or not np.all(np.isfinite(normal))
                    or not np.isclose(np.linalg.norm(normal), 1.0) or not np.isfinite(obj.bound)):
                raise ValueError("object constraint needs a finite unit normal and bound")
        c, ids, dof = self.c, self.ids, self.ids.arm_dof_adr
        t0 = time.perf_counter()
        mujoco.mj_comPos(self.model, data)
        mujoco.mj_jacSite(self.model, data, self._jacp, self._jacr, ids.tip_site)
        Jp, Jr = self._jacp[:, dof].copy(), self._jacr[:, dof].copy()
        q = data.qpos[ids.arm_qpos_adr]
        z = float(data.site_xpos[ids.tip_site][2])
        e_rot = orientation_error(data.site_xmat[ids.tip_site].reshape(3, 3), self.rot_des)

        # Quadratic cost 1/2 x^T G x - a^T x (quadprog form), assembled from weighted least squares.
        G = np.zeros((N_VAR, N_VAR))
        a = np.zeros(N_VAR)

        def add(J: np.ndarray, target: np.ndarray, w: float) -> None:
            G[:N_ARM, :N_ARM] += 2.0 * w * J.T @ J
            a[:N_ARM] += 2.0 * w * J.T @ target

        add(Jp[:2], u, float(c["w_xy"]))
        add(Jp[2:3], np.array([float(c["k_z"]) * (self.z_des - z)]), float(c["w_z"]))
        add(Jr, float(c["k_rot"]) * e_rot, float(c["w_rot"]))
        add(np.eye(N_ARM), float(c["k_post"]) * (self.q_posture - q), float(c["w_post"]))
        G[:N_ARM, :N_ARM] += 2.0 * float(c["reg"]) * np.eye(N_ARM)
        G[I_OBJ, I_OBJ] = 2.0 * float(c["w_slack_obj"])
        G[I_ARM, I_ARM] = 2.0 * float(c["w_slack_arm"])

        # Inequalities C x >= b.
        rows, rhs = [], []
        # Joint limits: velocity bounds that also keep the integrated target inside the range.
        lo = np.maximum(-self.qd_max, (self.q_lo - self.q_target) / self.dt)
        hi = np.minimum(self.qd_max, (self.q_hi - self.q_target) / self.dt)
        lo, hi = np.minimum(lo, 0.0), np.maximum(hi, 0.0)       # always allow standing still
        for i in range(N_ARM):
            e = np.zeros(N_VAR)
            e[i] = 1.0
            rows += [e, -e]
            rhs += [lo[i], -hi[i]]
        for i in (I_OBJ, I_ARM):                                # slacks >= 0
            e = np.zeros(N_VAR)
            e[i] = 1.0
            rows.append(e)
            rhs.append(0.0)
        # Cabinet barriers: grad h J qd + s_arm >= -alpha h for spheres within the activation range.
        clear = float("inf")
        n_active = 0
        cabinet_rows = []
        for h, grad, J in self.sphere_states(data):
            if not np.isfinite(h) or not np.all(np.isfinite(grad)) or not np.all(np.isfinite(J)):
                raise ValueError("non-finite cabinet barrier")
            clear = min(clear, h)
            if h < float(c["cabinet_activation"]):
                r = np.zeros(N_VAR)
                r[:N_ARM] = grad @ J
                r[I_ARM] = 1.0
                rows.append(r)
                rhs.append(-float(c["alpha"]) * (h - float(c["cabinet_margin"])))
                cabinet_rows.append((r[:N_ARM].copy(), rhs[-1]))
                n_active += 1
        if obj is not None:                                     # -(n^T J_xy qd) + s_obj >= -bound
            r = np.zeros(N_VAR)
            r[:N_ARM] = -(np.asarray(obj.normal, dtype=float) @ Jp[:2])
            r[I_OBJ] = 1.0
            rows.append(r)
            rhs.append(-float(obj.bound))

        x = self._solve(G, a, np.array(rows), np.array(rhs))
        status = "ok"
        if x is None:
            # Fallback: damped least squares on the planar command, clamped; no barriers.
            status = "fallback"
            lam = float(c["fallback_damping"])
            qd = Jp[:2].T @ np.linalg.solve(Jp[:2] @ Jp[:2].T + lam**2 * np.eye(2), u)
            x = np.zeros(N_VAR)
            x[:N_ARM] = np.clip(qd, lo, hi)
            # Report the required relaxation even though fallback does not enforce barriers.
            x[I_ARM] = max([0.0] + [bound - row @ x[:N_ARM] for row, bound in cabinet_rows])
            if obj is not None:
                x[I_OBJ] = max(0.0, float(obj.normal @ Jp[:2] @ x[:N_ARM]) - obj.bound)
        qd = x[:N_ARM]

        # Integrate into servo targets; feedforward for the PD servos (see module docstring). The
        # target moves linearly over the control step (`substep` advances it), not in one jump.
        self._q_from = self.q_target.copy()
        self.q_target = np.clip(self.q_target + qd * self.dt, self.q_lo, self.q_hi)
        bias = data.qfrc_bias[dof] if c["gravity_feedforward"] else 0.0
        self._ff = bias / self.kp + float(c["velocity_feedforward"]) * (self.kd / self.kp) * (self.q_target - self._q_from) / self.dt
        self._k = 0
        self.substep(data)
        return ArmStepInfo(qd=qd.copy(), tip_vel_cmd=Jp[:2] @ qd, slack_obj=float(max(x[I_OBJ], 0.0)),
                           slack_arm=float(max(x[I_ARM], 0.0)), status=status, min_link_clearance=clear,
                           solve_ms=1e3 * (time.perf_counter() - t0), n_active_cabinet=n_active,
                           extra={"barriers_enforced": status == "ok"})
