"""Known-robot prediction from encoder positions and applied commands only.

The nominal public model has contacts disabled. It is never copied from a hidden
episode model, and the predictor receives no true slab state or parameters.
"""

from __future__ import annotations

from collections import deque
from typing import Any

import mujoco
import numpy as np

from env.scene import build_model


class RobotMotionPredictor:
    """Reuse a compiled known-robot model while advancing one causal encoder sample."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.model, self.ids = build_model(cfg)
        self.model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
        self.data = mujoco.MjData(self.model)
        self.dt = float(self.model.opt.timestep)
        self.finger_dof = [self.model.jnt_dofadr[self.model.joint(name).id]
                           for name in ("finger_joint1", "finger_joint2")]
        self.history: deque[tuple[np.ndarray, np.ndarray]] = deque(maxlen=2)

    def reset(self) -> None:
        """Clear encoder history; two earlier samples are needed for a prediction."""
        self.history.clear()

    def update(self, observation: np.ndarray, fingers: np.ndarray) -> np.ndarray | None:
        """Return the completed interval's acceleration-equivalent innovation.

        observation[12:19] is measured arm position. observation[26:33] is the
        command actually applied during the interval ending at this sample.
        Gripper encoder positions are known robot state, not object measurements.
        """
        obs, fingers = np.asarray(observation, dtype=float), np.asarray(fingers, dtype=float)
        if obs.shape != (34,) or fingers.shape != (2,) or not np.all(np.isfinite(np.r_[obs, fingers])):
            raise ValueError("finite robot observations and finger encoders required")
        q = obs[12:19]
        residual = None
        if len(self.history) == 2:
            older_q, older_f = self.history[0]
            previous_q, previous_f = self.history[1]
            model, data, ids = self.model, self.data, self.ids
            data.qpos[:] = model.qpos0
            data.qpos[ids.arm_qpos_adr] = previous_q
            data.qpos[ids.finger_qpos_adr] = previous_f
            data.qvel[:] = 0
            data.qvel[ids.arm_dof_adr] = (previous_q - older_q) / self.dt
            data.qvel[self.finger_dof] = (previous_f - older_f) / self.dt
            data.ctrl[:] = 0
            data.ctrl[ids.arm_actuator_ids] = obs[26:33]
            data.qacc_warmstart[:] = 0
            mujoco.mj_step(model, data)
            residual = (q - data.qpos[ids.arm_qpos_adr]) / self.dt ** 2
            if not np.all(np.isfinite(residual)):
                raise ValueError("non-finite robot-motion residual")
        self.history.append((q.copy(), fingers.copy()))
        return residual


def acceleration_innovations(observations: np.ndarray, cfg: dict[str, Any],
                             finger_positions: np.ndarray | None = None) -> np.ndarray:
    """Batch the same streaming predictor; absent finger encoders mean the zero approximation."""
    obs = np.asarray(observations, dtype=float)
    if obs.ndim != 2 or obs.shape[1] != 34 or not np.all(np.isfinite(obs)):
        raise ValueError("finite 34-column observations required")
    fingers = np.zeros((len(obs), 2)) if finger_positions is None else np.asarray(finger_positions, dtype=float)
    if fingers.shape != (len(obs), 2) or not np.all(np.isfinite(fingers)):
        raise ValueError("finite measured robot finger positions required")
    predictor = RobotMotionPredictor(cfg)
    residuals = np.zeros((len(obs), 7))
    for index, sample in enumerate(obs):
        residual = predictor.update(sample, fingers[index])
        if residual is not None:
            residuals[index] = residual
    return residuals
