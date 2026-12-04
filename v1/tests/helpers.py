"""Shared test helpers: self-collision fixture and physics-rate peak tracker."""

from __future__ import annotations

import mujoco
import numpy as np

# Gripper-to-base self-collision fixture.
SELF_COLLISION_Q: list[float] = [
    0.7936381933528991,
    -0.8116399619540988,
    -2.6598748181993264,
    -3.022184038143356,
    1.8152757280698988,
    3.423588526337011,
    0.6179116662605004,
]
SELF_COLLISION_EXPECTED_PAIR: tuple[str, str] = ("hand", "link0")


class PeakTracker:
    """Per-substep maxima measured at the physics rate.

    Called by `step_with_checks` with poses synchronized to qpos/qvel; reads no contacts.
    """

    def __init__(self, ids, cfg, slab0=None, tip0=None):
        self.ids, self.cfg = ids, cfg
        self.slab0, self.tip0 = slab0, tip0
        self.finger_q = self.tip_height_err = 0.0
        self.slab_disp = self.slab_speed = self.tip_drift = self.arm_qvel = 0.0

    def __call__(self, data: mujoco.MjData) -> None:
        ids = self.ids
        self.finger_q = max(self.finger_q, float(np.max(data.qpos[ids.finger_qpos_adr])))
        tip = data.site_xpos[ids.tip_site]
        self.tip_height_err = max(self.tip_height_err, abs(float(tip[2]) - self.cfg["tip"]["height"]))
        sa, sd = ids.slab_qpos_adr, ids.slab_dof_adr
        self.slab_speed = max(self.slab_speed, float(np.linalg.norm(data.qvel[sd:sd + 3])))
        self.arm_qvel = max(self.arm_qvel, float(np.max(np.abs(data.qvel[ids.arm_dof_adr]))))
        if self.slab0 is not None:
            self.slab_disp = max(self.slab_disp, float(np.linalg.norm(data.qpos[sa:sa + 3] - self.slab0)))
        if self.tip0 is not None:
            self.tip_drift = max(self.tip_drift, float(np.linalg.norm(tip - self.tip0)))

    def peaks(self) -> dict[str, float]:
        """All tracked maxima by name."""
        return {k: getattr(self, k) for k in
                ("finger_q", "tip_height_err", "slab_disp", "slab_speed", "tip_drift", "arm_qvel")}
