"""Scene construction for the Franka edge-sliding task.

Builds the MuJoCo model from `configs/env.yaml` by loading the verbatim Menagerie
`panda.xml` into an `MjSpec` and editing it in code; the asset folder itself is never
modified.

Contact model:
- Scene contacts are explicit `<pair>`s only: finger boxes-slab, slab-counter,
  robot links-cabinet. Scene geoms have contype = conaffinity = 0.
- Robot self-collision uses one contype/conaffinity bit on robot collision geoms only,
  with MuJoCo's weld/parent filtering plus excludes (Menagerie link0-link1, our
  left_finger-right_finger).
- Hand-slab, link7-slab and finger-counter are NOT physical contacts; they are
  monitored geometrically in `env.contacts.OverlapMonitor`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ENV_CONFIG = REPO_ROOT / "configs" / "env.yaml"

ARM_BODIES: tuple[str, ...] = (
    "link0", "link1", "link2", "link3", "link4", "link5", "link6", "link7", "hand",
)
FINGER_BODIES: tuple[str, ...] = ("left_finger", "right_finger")
ROBOT_BODIES: tuple[str, ...] = ARM_BODIES + FINGER_BODIES
ARM_JOINTS: tuple[str, ...] = tuple(f"joint{i}" for i in range(1, 8))
FINGER_JOINTS: tuple[str, ...] = ("finger_joint1", "finger_joint2")
ARM_ACTUATORS: tuple[str, ...] = tuple(f"actuator{i}" for i in range(1, 8))
GRIPPER_ACTUATOR = "actuator8"
FINGER_BOX_PARTS: tuple[str, ...] = ("distal", "proximal")

TIP_SITE = "tip"
SLAB_BODY = "slab"
SLAB_GEOM = "slab"
SLAB_JOINT = "slab_free"
COUNTER_GEOM = "counter"
CABINET_GEOM = "cabinet"
FLOOR_GEOM = "floor"

_INTEGRATORS = {
    "euler": mujoco.mjtIntegrator.mjINT_EULER,
    "rk4": mujoco.mjtIntegrator.mjINT_RK4,
    "implicit": mujoco.mjtIntegrator.mjINT_IMPLICIT,
    "implicitfast": mujoco.mjtIntegrator.mjINT_IMPLICITFAST,
}
CONES = {
    "pyramidal": mujoco.mjtCone.mjCONE_PYRAMIDAL,
    "elliptic": mujoco.mjtCone.mjCONE_ELLIPTIC,
}
SLAB_COUNTER_PAIR = "pair_slab_counter"


def load_env_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load the environment YAML config (default `configs/env.yaml`)."""
    cfg_path = Path(path) if path is not None else DEFAULT_ENV_CONFIG
    with open(cfg_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def finger_box_name(finger_body: str, part: str) -> str:
    """Name of the collision box `part` ('distal'/'proximal') on `finger_body`."""
    return f"{finger_body}_{part}_box"


def yaw_quat(yaw: float) -> list[float]:
    """Unit quaternion (w, x, y, z) for a rotation `yaw` about world z."""
    return [float(np.cos(yaw / 2.0)), 0.0, 0.0, float(np.sin(yaw / 2.0))]


# --------------------------------------------------------------------------- spec edits


def _configure_robot_collisions(spec: mujoco.MjSpec, cfg: dict[str, Any]) -> None:
    """Give robot collision geoms the self-collision bit; swap finger meshes for boxes.

    Visual geoms (Menagerie class 'visual', contype = conaffinity = 0) are left untouched.
    Unnamed collision geoms get names `<body>_col<k>` so explicit pairs can reference them.
    """
    bit = int(cfg["self_collision"]["bit"])
    for body_name in ARM_BODIES:
        body = spec.body(body_name)
        k = 0
        for geom in body.geoms:
            if geom.contype == 0 and geom.conaffinity == 0:
                continue  # visual geom
            geom.contype = bit
            geom.conaffinity = bit
            if not geom.name:
                geom.name = f"{body_name}_col{k}"
            k += 1

    finger_cfg = cfg["fingers"]
    for body_name in FINGER_BODIES:
        body = spec.body(body_name)
        # Use box primitives in place of the finger collision meshes.
        # Menagerie's finger mesh and the 5 inner pads are disabled (pads face each
        # other when closed and are not used for pushing).
        for geom in body.geoms:
            geom.contype = 0
            geom.conaffinity = 0
        for part in FINGER_BOX_PARTS:
            box = finger_cfg[f"{part}_box"]
            body.add_geom(
                name=finger_box_name(body_name, part),
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=list(box["half_size"]),
                pos=list(box["pos"]),
                contype=bit,
                conaffinity=bit,
                group=3,
                rgba=list(finger_cfg["rgba"]),
            )


def _add_tip_site(spec: mujoco.MjSpec, cfg: dict[str, Any]) -> None:
    """Add the `tip` site midway between the closed distal finger boxes.

    The right finger is the left finger rotated 180 deg about hand z. The midpoint
    lies on the hand z axis at 0.0584 + 0.045 = 0.1034 m.
    """
    finger_z = float(spec.body("left_finger").pos[2])
    distal_z = float(cfg["fingers"]["distal_box"]["pos"][2])
    spec.body("hand").add_site(
        name=TIP_SITE,
        pos=[0.0, 0.0, finger_z + distal_z],
        size=[0.004, 0.004, 0.004],
        rgba=[1.0, 1.0, 0.0, 1.0],
    )


def _add_counter_and_floor(spec: mujoco.MjSpec, cfg: dict[str, Any]) -> None:
    """Counter box with its top at z = 0, and a visual-only floor below the drop edge."""
    c = cfg["counter"]
    half_x = (c["x_max"] - c["x_min"]) / 2.0
    spec.worldbody.add_geom(
        name=COUNTER_GEOM,
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[half_x, c["y_half"], c["thickness"] / 2.0],
        pos=[c["x_min"] + half_x, 0.0, -c["thickness"] / 2.0],
        contype=0,
        conaffinity=0,
        rgba=list(c["rgba"]),
    )
    spec.worldbody.add_geom(
        name=FLOOR_GEOM,
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[2.0, 2.0, 0.05],
        pos=[0.0, 0.0, -c["floor_drop"]],
        contype=0,
        conaffinity=0,
        rgba=[0.3, 0.3, 0.3, 1.0],
    )


def slab_box_inertia(half_size: list[float], mass: float) -> list[float]:
    """Principal inertia of a uniform box with the given half-sizes: I_x = m/3 (hy^2 + hz^2) etc."""
    hx, hy, hz = half_size
    return [mass / 3.0 * (hy**2 + hz**2), mass / 3.0 * (hx**2 + hz**2), mass / 3.0 * (hx**2 + hy**2)]


def _add_slab(spec: mujoco.MjSpec, cfg: dict[str, Any]) -> None:
    """Free-floating slab resting on the counter at its configured start pose.

    The inertial is explicit, with a small compile-time COM offset
    (`params.compile_ipos_offset`). Then the compiled inertial frame differs from the body
    frame, MuJoCo keeps its general inertial path, and runtime COM changes take effect.
    `build_model` resets the offset to the nominal 0.
    """
    s = cfg["slab"]
    half = list(s["half_size"])
    mass = float(s["mass"])
    body = spec.worldbody.add_body(
        name=SLAB_BODY,
        pos=[s["start_xy"][0], s["start_xy"][1], half[2]],
        quat=yaw_quat(float(s["start_yaw"])),
    )
    body.explicitinertial = True
    body.mass = mass
    body.ipos = [float(cfg["params"]["compile_ipos_offset"]), 0.0, 0.0]
    body.inertia = slab_box_inertia(half, mass)
    body.add_freejoint(name=SLAB_JOINT)
    body.add_geom(
        name=SLAB_GEOM,
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=half,
        contype=0,
        conaffinity=0,
        rgba=list(s["rgba"]),
    )


def _extend_keyframes(spec: mujoco.MjSpec, cfg: dict[str, Any]) -> None:
    """Append the slab start state to every keyframe's qpos.

    Menagerie's `home` key has 9 qpos (arm + fingers); the slab free joint adds 7, and
    MuJoCo rejects keys whose qpos size differs from nq.
    The asset file is unchanged; only the in-memory spec is edited.
    """
    keys = getattr(spec, "keys", None)
    if keys is None:  # fallback if this binding has no `keys` list
        keys = [spec.key("home")]
    slab_q = slab_start_qpos(cfg).tolist()
    for key in keys:
        qpos = list(key.qpos)
        if qpos:
            key.qpos = qpos + slab_q


def _add_cabinet(spec: mujoco.MjSpec, cfg: dict[str, Any], height: float) -> None:
    """Wall-cabinet box whose underside is `height` above the counter."""
    cab = cfg["cabinet"]
    half_x = (cab["front_x"] - cab["wall_x"]) / 2.0
    spec.worldbody.add_geom(
        name=CABINET_GEOM,
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[half_x, cab["y_half"], cab["thickness"] / 2.0],
        pos=[cab["wall_x"] + half_x, 0.0, height + cab["thickness"] / 2.0],
        contype=0,
        conaffinity=0,
        rgba=list(cab["rgba"]),
    )


def _robot_collision_geom_names(spec: mujoco.MjSpec) -> list[str]:
    """Names of all robot geoms that carry a collision bit (after configuration)."""
    names = []
    for body_name in ROBOT_BODIES:
        for geom in spec.body(body_name).geoms:
            if geom.contype != 0 or geom.conaffinity != 0:
                names.append(geom.name)
    return names


def _add_contact_pairs(spec: mujoco.MjSpec, cfg: dict[str, Any]) -> None:
    """Explicit scene contact pairs: the contact whitelist, nothing else."""
    con = cfg["contact"]
    tors, roll = float(con["torsional_friction"]), float(con["rolling_friction"])

    def friction(mu: float) -> list[float]:
        return [mu, mu, tors, roll, roll]

    # Fingers-slab.
    mu_f = float(cfg["fingers"]["slab_friction"])
    for body_name in FINGER_BODIES:
        for part in FINGER_BOX_PARTS:
            spec.add_pair(
                name=f"pair_{finger_box_name(body_name, part)}_slab",
                geomname1=finger_box_name(body_name, part),
                geomname2=SLAB_GEOM,
                condim=int(con["condim"]),
                friction=friction(mu_f),
            )
    # Set slab-counter friction on an explicit pair to avoid MuJoCo's default
    # maximum-combination rule for geom friction.
    spec.add_pair(
        name=SLAB_COUNTER_PAIR,
        geomname1=SLAB_GEOM,
        geomname2=COUNTER_GEOM,
        condim=int(con["condim"]),
        friction=friction(float(con["slab_counter_friction"])),
    )
    # Robot links-cabinet. link0 is welded to the world (static), so it is skipped.
    for geom_name in _robot_collision_geom_names(spec):
        if geom_name.startswith("link0_"):
            continue
        spec.add_pair(
            name=f"pair_{geom_name}_cabinet",
            geomname1=geom_name,
            geomname2=CABINET_GEOM,
            condim=int(con["condim"]),
        )


def _add_excludes(spec: mujoco.MjSpec, cfg: dict[str, Any]) -> None:
    """Self-collision excludes beyond Menagerie's own link0-link1 exclude."""
    for body1, body2 in cfg["self_collision"]["extra_excludes"]:
        spec.add_exclude(bodyname1=str(body1), bodyname2=str(body2))


def _add_finger_lock(spec: mujoco.MjSpec) -> None:
    """Fallback: pin finger_joint1 at 0; Menagerie's equality ties joint2 to it."""
    spec.add_equality(
        name="finger_lock",
        type=mujoco.mjtEq.mjEQ_JOINT,
        objtype=mujoco.mjtObj.mjOBJ_JOINT,
        name1=FINGER_JOINTS[0],
        data=[0.0] * 11,  # polycoef all zero: q1 = 0
    )


def build_spec(cfg: dict[str, Any], cabinet_height: float | None = None) -> mujoco.MjSpec:
    """Return the edited `MjSpec` for the scene with the given cabinet height."""
    height = float(cfg["cabinet"]["default_height"] if cabinet_height is None else cabinet_height)
    panda_xml = REPO_ROOT / cfg["paths"]["panda_xml"]
    spec = mujoco.MjSpec.from_file(str(panda_xml))

    spec.option.timestep = float(cfg["sim"]["timestep"])
    spec.option.integrator = _INTEGRATORS[cfg["sim"]["integrator"]]
    spec.option.cone = CONES[cfg["sim"]["cone"]]

    _configure_robot_collisions(spec, cfg)
    _add_tip_site(spec, cfg)
    _add_counter_and_floor(spec, cfg)
    _add_slab(spec, cfg)
    _extend_keyframes(spec, cfg)
    _add_cabinet(spec, cfg, height)
    _add_contact_pairs(spec, cfg)
    _add_excludes(spec, cfg)
    if cfg["gripper"]["lock_fingers"]:
        _add_finger_lock(spec)
    spec.worldbody.add_light(pos=[0.3, 0.0, 2.0], dir=[0.0, 0.0, -1.0])
    return spec


# --------------------------------------------------------------------------- compiled model


@dataclass(frozen=True)
class SceneIds:
    """Ids and addresses into the compiled scene model."""

    arm_qpos_adr: np.ndarray
    arm_dof_adr: np.ndarray
    arm_joint_ids: np.ndarray
    finger_qpos_adr: np.ndarray
    arm_actuator_ids: np.ndarray
    gripper_actuator_id: int
    tip_site: int
    hand_body: int
    slab_body: int
    slab_geom: int
    slab_qpos_adr: int  # 7 values: pos(3) + quat(4)
    slab_dof_adr: int   # 6 values
    slab_counter_pair: int
    counter_geom: int
    cabinet_geom: int
    robot_collision_geoms: tuple[int, ...]
    finger_box_geoms: tuple[int, ...]
    distal_box_geoms: tuple[int, ...]
    hand_collision_geoms: tuple[int, ...]
    link7_collision_geoms: tuple[int, ...]
    cabinet_height: float


def scene_ids(model: mujoco.MjModel, cabinet_height: float) -> SceneIds:
    """Collect ids used throughout the env from a compiled scene model."""
    robot_body_ids = {model.body(n).id for n in ROBOT_BODIES}
    robot_col = tuple(
        g for g in range(model.ngeom)
        if model.geom_bodyid[g] in robot_body_ids
        and (model.geom_contype[g] != 0 or model.geom_conaffinity[g] != 0)
    )

    def body_col(name: str) -> tuple[int, ...]:
        bid = model.body(name).id
        return tuple(g for g in robot_col if model.geom_bodyid[g] == bid)

    finger_boxes = tuple(
        model.geom(finger_box_name(f, p)).id for f in FINGER_BODIES for p in FINGER_BOX_PARTS
    )
    distal = tuple(model.geom(finger_box_name(f, "distal")).id for f in FINGER_BODIES)
    slab_joint = model.joint(SLAB_JOINT)
    return SceneIds(
        arm_qpos_adr=np.array([model.joint(j).qposadr[0] for j in ARM_JOINTS]),
        arm_dof_adr=np.array([model.joint(j).dofadr[0] for j in ARM_JOINTS]),
        arm_joint_ids=np.array([model.joint(j).id for j in ARM_JOINTS]),
        finger_qpos_adr=np.array([model.joint(j).qposadr[0] for j in FINGER_JOINTS]),
        arm_actuator_ids=np.array([model.actuator(a).id for a in ARM_ACTUATORS]),
        gripper_actuator_id=model.actuator(GRIPPER_ACTUATOR).id,
        tip_site=model.site(TIP_SITE).id,
        hand_body=model.body("hand").id,
        slab_body=model.body(SLAB_BODY).id,
        slab_geom=model.geom(SLAB_GEOM).id,
        slab_qpos_adr=int(slab_joint.qposadr[0]),
        slab_dof_adr=int(slab_joint.dofadr[0]),
        slab_counter_pair=int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_PAIR, SLAB_COUNTER_PAIR)),
        counter_geom=model.geom(COUNTER_GEOM).id,
        cabinet_geom=model.geom(CABINET_GEOM).id,
        robot_collision_geoms=robot_col,
        finger_box_geoms=finger_boxes,
        distal_box_geoms=distal,
        hand_collision_geoms=body_col("hand"),
        link7_collision_geoms=body_col("link7"),
        cabinet_height=float(cabinet_height),
    )


def build_model(
    cfg: dict[str, Any], cabinet_height: float | None = None
) -> tuple[mujoco.MjModel, SceneIds]:
    """Compile the scene; return the model and its `SceneIds`.

    The slab's compile-time COM offset is removed here, and the derived constants are
    recomputed on scratch data, so every returned model has the nominal (zero) COM
    offset even if `apply_params` is never called.
    """
    height = float(cfg["cabinet"]["default_height"] if cabinet_height is None else cabinet_height)
    model = build_spec(cfg, height).compile()
    ids = scene_ids(model, height)
    model.body_ipos[ids.slab_body] = 0.0
    mujoco.mj_setConst(model, mujoco.MjData(model))
    return model, ids


def slab_start_qpos(cfg: dict[str, Any]) -> np.ndarray:
    """Slab free-joint qpos (x, y, z, qw, qx, qy, qz) at its configured start pose."""
    s = cfg["slab"]
    return np.array(
        [s["start_xy"][0], s["start_xy"][1], s["half_size"][2], *yaw_quat(float(s["start_yaw"]))]
    )


def start_tip_target(cfg: dict[str, Any]) -> np.ndarray:
    """Tip position for the start pose: finger face `tip_gap` behind the slab's rear face."""
    s = cfg["slab"]
    finger_half_x = float(cfg["fingers"]["distal_box"]["half_size"][0])
    x = s["start_xy"][0] - s["half_size"][0] - cfg["init"]["tip_gap"] - finger_half_x
    return np.array([x, s["start_xy"][1], cfg["tip"]["height"]])


def reset_to_start(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    ids: SceneIds,
    cfg: dict[str, Any],
    q_arm: np.ndarray,
) -> None:
    """Reset `data` to arm at `q_arm`, gripper closed, slab at its start pose; run forward."""
    mujoco.mj_resetData(model, data)
    data.qpos[ids.arm_qpos_adr] = q_arm
    data.qpos[ids.finger_qpos_adr] = 0.0
    adr = ids.slab_qpos_adr
    data.qpos[adr:adr + 7] = slab_start_qpos(cfg)
    data.ctrl[ids.arm_actuator_ids] = q_arm
    data.ctrl[ids.gripper_actuator_id] = float(cfg["gripper"]["ctrl_closed"])
    mujoco.mj_forward(model, data)
