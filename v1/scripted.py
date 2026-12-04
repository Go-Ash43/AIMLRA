"""S0: public-state rear approach and a fixed push/deceleration schedule."""

from __future__ import annotations

import copy
from typing import Any, Mapping

import numpy as np
import yaml

from env.scene import REPO_ROOT, load_env_config
from env.safety import finite_vector

CONFIG = REPO_ROOT / "configs/scripted.yaml"
HIDDEN = {"mu", "mass", "com_offset", "actual_com", "mu_eff", "slab_pose_true", "contact_true"}


def load_config():
    """Load the recorded S0 schedule; no environment parameter is inferred."""
    return yaml.safe_load(CONFIG.read_text())


class ScriptedController:
    """Approach, push, decelerate, and latch stop at the public band centre."""

    def __init__(self, config: Mapping[str, Any] | None = None):
        self.config = copy.deepcopy(load_config() if config is None else dict(config))
        self.env_config = load_env_config()
        values = [v for key, v in self.config.items() if key != "validation"]
        if not np.all(np.isfinite(values)) or any(v <= 0 for v in values):
            raise ValueError("scripted schedule values must be positive and finite")
        if self.config["minimum_push_speed"] > self.config["cruise_speed"]:
            raise ValueError("creep speed cannot exceed cruise speed")
        self.reset()

    def reset(self, seed: int | None = None):
        """Clear phase latches; seed is accepted for the common controller interface."""
        self.phase = "approach"
        self.last_info = {}

    def act(self, state: Mapping[str, Any]):
        """Return an SI planar velocity using only public filtered/known robot state."""
        if HIDDEN.intersection(state):
            raise ValueError("hidden physics or evaluator truth must not enter S0")
        pose = finite_vector(state["pose"], 3, "public pose")
        tip = finite_vector(state["tip_pos"], 3, "tip position")
        overhang, target = float(state["overhang"]), float(state["band_target"])
        if not np.all(np.isfinite([overhang, target])):
            raise ValueError("overhang and target must be finite")
        c, e = self.config, self.env_config
        normal = np.array([np.cos(pose[2]), np.sin(pose[2])])
        half = e["fingers"]["distal_box"]["half_size"]
        support = half[0] * abs(normal[0]) + 2 * half[1] * abs(normal[1])
        rear = pose[:2] - (e["slab"]["half_size"][0] + support) * normal
        error = rear - tip[:2]
        remaining = target - overhang
        if remaining <= 0:
            self.phase = "stop"
        if self.phase == "approach" and (state.get("contact") is True or
                (error[0] <= c["approach_gap"] and abs(error[1]) <= c["alignment_tolerance"])):
            self.phase = "push"
        if self.phase == "stop":
            command = np.zeros(2)
        else:
            lateral = np.clip(c["lateral_gain"] * error[1], -c["maximum_lateral_speed"], c["maximum_lateral_speed"])
            if self.phase == "approach":
                forward = np.clip(c["approach_gain"] * error[0], 0, c["approach_speed"])
            else:
                forward = c["cruise_speed"] * min(1., remaining / c["deceleration_distance"])
                forward = max(c["minimum_push_speed"], forward)
            command = np.array([forward, lateral])
            speed = np.linalg.norm(command)
            command *= min(1., e["task"]["max_tip_speed"] / max(speed, np.finfo(float).tiny))
        self.last_info = {"phase": self.phase, "remaining": remaining, "rear_error": error.copy()}
        return command
