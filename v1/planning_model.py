"""Reduced, rollout-compatible MuJoCo dynamics, outside the frozen env.

Only public estimated object state and known tip kinematics initialize this model.
Unknown physics default to nominal; the evaluator's oracle is explicit. The two
planar slide joints leave translation free while constraining yaw and tip height.
Finite, high pusher inertia approximates prescribed motion without a Python
physics callback. Arm/cabinet constraints and proximal fingers are approximations
measured by the separate full-arm validation, not a safety guarantee.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping
from xml.etree.ElementTree import Element, SubElement, tostring

import mujoco
import numpy as np
import yaml

from env.params import NominalParams, SlabParams, apply_params, validate_params
from env.scene import REPO_ROOT, load_env_config, slab_box_inertia, yaw_quat

DEFAULT_CONFIG = REPO_ROOT / "configs/planning.yaml"


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text())


def _vector(value, size: int, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.shape != (size,) or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a finite {size}-vector")
    return array.copy()


def _text(values) -> str:
    return " ".join(str(float(v)) for v in values)


@dataclass(frozen=True)
class PlanningIds:
    slab_body: int
    slab_counter_pair: int
    slab_qpos: int
    slab_dof: int
    pusher_qpos: np.ndarray
    pusher_dof: np.ndarray


class PlanningModel:
    """One model/data pair. Call reset(public_state), then step(planar_command).

    Commands last one 40 ms controller interval. Speed and acceleration limits
    apply once per interval; built-in velocity actuators implement lag at 10 ms.
    Raw model/data are available for future mujoco.rollout consumers, which must
    preprocess controls with the same rate limit and preserve the previous command.
    """

    def __init__(self, config: Mapping[str, Any] | None = None):
        self.config = copy.deepcopy(load_config() if config is None else dict(config))
        self.env_config = load_env_config()
        c, e = self.config, self.env_config
        self.dt = float(c["timestep"])
        self.control_period = float(c["control_period"])
        self.pusher_mass = float(c["pusher_mass"])
        lag = json.loads((REPO_ROOT / c["lag_path"]).read_text())
        self.tau = float(lag[c["lag_key"]] if c["tau_override"] is None else c["tau_override"])
        if not all(np.isfinite(v) and v > 0 for v in
                   (self.dt, self.control_period, self.pusher_mass, self.tau)):
            raise ValueError("timestep, control period, mass and tau must be finite and positive")
        ratio = self.control_period / self.dt
        if not np.isclose(ratio, round(ratio), rtol=0, atol=1e-12):
            raise ValueError("control period must contain an integer number of physics steps")
        if c["integrator"] != "implicitfast":
            raise ValueError("the lag discretization requires implicitfast")
        self.substeps = int(round(ratio))
        self.nominal_parameters = SlabParams(**{**c["nominal"],
                                               "com_offset": tuple(c["nominal"]["com_offset"])})
        validate_params(self.nominal_parameters, e["params"]["limits"])
        # Implicit velocity damping gives v'=(v + dt*kv/m*u)/(1+dt*kv/m).
        # Choosing kv this way matches exp(-dt/tau) exactly in unconstrained motion.
        self.kv = self.pusher_mass * np.expm1(self.dt / self.tau) / self.dt
        if not np.isfinite(self.kv):
            raise ValueError("lag actuator gain is not finite")
        self.xml = self._mjcf()
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        m = self.model
        slab = m.joint("slab_free").id
        joints = [m.joint(name).id for name in ("pusher_x", "pusher_y")]
        self.ids = PlanningIds(m.body("slab").id, m.pair("pair_slab_counter").id,
                               int(m.jnt_qposadr[slab]), int(m.jnt_dofadr[slab]),
                               m.jnt_qposadr[joints].copy(), m.jnt_dofadr[joints].copy())
        # Keep the compiler's general inertial path, then remove the compile offset.
        m.body_ipos[self.ids.slab_body] = 0
        mujoco.mj_setConst(m, mujoco.MjData(m))
        self._nominal = NominalParams.capture(m, self.ids)
        self.data = mujoco.MjData(m)
        self._ready = False
        self.previous_command = np.zeros(2)

    def _mjcf(self) -> str:
        e = self.env_config
        half = e["slab"]["half_size"]
        distal = e["fingers"]["distal_box"]["half_size"]
        self.pusher_half_size = np.array([distal[0], 2 * distal[1], distal[2]])
        c = e["counter"]
        root = Element("mujoco", model="edge_slide_reduced")
        SubElement(root, "option", timestep=str(self.dt), integrator="implicitfast",
                   cone=e["sim"]["cone"], gravity="0 0 -9.81")
        default = SubElement(root, "default")
        SubElement(default, "geom", contype="0", conaffinity="0")
        world = SubElement(root, "worldbody")
        SubElement(world, "geom", name="counter", type="box",
                   size=_text([(c["x_max"] - c["x_min"]) / 2, c["y_half"], c["thickness"] / 2]),
                   pos=_text([(c["x_max"] + c["x_min"]) / 2, 0, -c["thickness"] / 2]))
        slab = SubElement(world, "body", name="slab", pos=_text([*e["slab"]["start_xy"], half[2]]))
        SubElement(slab, "freejoint", name="slab_free")
        SubElement(slab, "inertial", mass=str(e["slab"]["mass"]),
                   pos=_text([e["params"]["compile_ipos_offset"], 0, 0]),
                   diaginertia=_text(slab_box_inertia(half, e["slab"]["mass"])))
        SubElement(slab, "geom", name="slab", type="box", size=_text(half))
        pusher = SubElement(world, "body", name="pusher", pos=_text([0, 0, e["tip"]["height"]]))
        SubElement(pusher, "joint", name="pusher_x", type="slide", axis="1 0 0")
        SubElement(pusher, "joint", name="pusher_y", type="slide", axis="0 1 0")
        SubElement(pusher, "inertial", pos="0 0 0", mass=str(self.pusher_mass),
                   diaginertia=_text(slab_box_inertia(self.pusher_half_size, self.pusher_mass)))
        SubElement(pusher, "geom", name="pusher", type="box", size=_text(self.pusher_half_size),
                   quat=_text(yaw_quat(e["tip"]["hand_yaw"])))
        contacts = SubElement(root, "contact")
        for name, first, second, mu in (("pair_slab_counter", "slab", "counter", e["contact"]["slab_counter_friction"]),
                                        ("pair_pusher_slab", "pusher", "slab", e["fingers"]["slab_friction"])):
            SubElement(contacts, "pair", name=name, geom1=first, geom2=second,
                       condim=str(e["contact"]["condim"]),
                       friction=_text([mu, mu, e["contact"]["torsional_friction"],
                                       e["contact"]["rolling_friction"], e["contact"]["rolling_friction"]]))
        actuators = SubElement(root, "actuator")
        for name in ("pusher_x", "pusher_y"):
            SubElement(actuators, "velocity", name=name, joint=name, kv=str(self.kv))
        return tostring(root, encoding="unicode")

    def reset(self, public_state: Mapping[str, Any], *, previous_command=(0.0, 0.0),
              oracle: bool = False, parameters: SlabParams | None = None) -> dict[str, Any]:
        # Select required fields explicitly: never accept an episode or true-info dict.
        forbidden = {"mu", "mass", "com_offset", "actual_com", "mu_eff", "slab_pose_true"}
        if forbidden.intersection(public_state):
            raise ValueError("hidden physics/truth must not enter public planning state")
        if parameters is not None and not oracle:
            raise ValueError("true parameters require explicit oracle=True")
        pose = _vector(public_state["pose"], 3, "pose")
        velocity = _vector(public_state["velocity"], 3, "velocity")
        tip_pos = _vector(public_state["tip_pos"], 3, "tip_pos")
        tip_vel = _vector(public_state["tip_vel"], 3, "tip_vel")
        previous = _vector(previous_command, 2, "previous_command")
        if np.linalg.norm(previous) > self.env_config["task"]["max_tip_speed"] + 1e-12:
            raise ValueError("previous command exceeds speed limit")
        chosen = self.nominal_parameters if parameters is None else parameters
        apply_params(self.model, self.ids, self._nominal, chosen, self.env_config["params"]["limits"])
        mujoco.mj_resetData(self.model, self.data)
        d, ids = self.data, self.ids
        d.qpos[ids.slab_qpos:ids.slab_qpos + 7] = [*pose[:2], self.env_config["slab"]["half_size"][2], *yaw_quat(pose[2])]
        d.qvel[ids.slab_dof:ids.slab_dof + 6] = [*velocity[:2], 0, 0, 0, velocity[2]]
        d.qpos[ids.pusher_qpos] = tip_pos[:2]
        d.qvel[ids.pusher_dof] = tip_vel[:2]
        self.previous_command = previous
        d.ctrl[:] = previous
        mujoco.mj_forward(self.model, d)
        self._ready = True
        return self.state()

    def step(self, command) -> dict[str, Any]:
        if not self._ready:
            raise RuntimeError("reset before stepping")
        requested = _vector(command, 2, "command")
        task = self.env_config["task"]
        speed = np.linalg.norm(requested)
        if speed > task["max_tip_speed"]:
            requested *= task["max_tip_speed"] / speed
        delta = requested - self.previous_command
        change = np.linalg.norm(delta)
        limit = task["max_acceleration"] * self.control_period
        if change > limit:
            requested = self.previous_command + delta * (limit / change)
        self.data.ctrl[:] = requested
        self.previous_command = requested.copy()
        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)
            if not (np.all(np.isfinite(self.data.qpos)) and np.all(np.isfinite(self.data.qvel))):
                raise FloatingPointError("non-finite planning state")
        return self.state()

    def state(self) -> dict[str, Any]:
        if not self._ready:
            raise RuntimeError("reset before reading state")
        d, ids = self.data, self.ids
        q = d.qpos[ids.slab_qpos:ids.slab_qpos + 7]
        w, x, y, z = q[3:]
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        v = d.qvel[ids.slab_dof:ids.slab_dof + 6]
        return {"pose": np.array([*q[:2], yaw]), "position": q[:3].copy(),
                "velocity": np.array([*v[:2], v[5]]),
                "tip_pos": np.array([*d.qpos[ids.pusher_qpos], self.env_config["tip"]["height"]]),
                "tip_vel": np.array([*d.qvel[ids.pusher_dof], 0.0]),
                "t": float(d.time), "command": self.previous_command.copy()}

    def get_state(self) -> dict[str, Any]:
        """In-process snapshot, including integration warm starts and command history."""
        self.state()
        spec = mujoco.mjtState.mjSTATE_INTEGRATION
        physical = np.empty(mujoco.mj_stateSize(self.model, spec))
        mujoco.mj_getState(self.model, self.data, physical, spec)
        return {"physical": physical, "command": self.previous_command.copy(),
                "parameters": SlabParams(float(self.model.pair_friction[self.ids.slab_counter_pair, 0]),
                                          float(self.model.body_mass[self.ids.slab_body]),
                                          tuple(self.model.body_ipos[self.ids.slab_body, :2]))}

    def set_state(self, snapshot: Mapping[str, Any]) -> None:
        """Restore only a snapshot from this model geometry; never a sensor input."""
        spec = mujoco.mjtState.mjSTATE_INTEGRATION
        physical = _vector(snapshot["physical"], mujoco.mj_stateSize(self.model, spec), "physical")
        command = _vector(snapshot["command"], 2, "command")
        apply_params(self.model, self.ids, self._nominal, snapshot["parameters"], self.env_config["params"]["limits"])
        mujoco.mj_setState(self.model, self.data, physical, spec)
        mujoco.mj_forward(self.model, self.data)
        self.previous_command = command
        self._ready = True
