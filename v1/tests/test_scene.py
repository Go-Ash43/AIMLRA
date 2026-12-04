"""Scene geometry, inverse kinematics, collision checks and simulation stability."""

from __future__ import annotations

import json

import mujoco
import numpy as np
import pytest

from env.contacts import (
    OverlapMonitor,
    classify_contacts,
    collidable_pairs,
    refresh_positions,
    step_with_checks,
)
from env.kinematics import hand_target_rotation, orientation_error, solve_tip_ik
from env.scene import (
    CABINET_GEOM,
    COUNTER_GEOM,
    FINGER_BODIES,
    FINGER_BOX_PARTS,
    SLAB_GEOM,
    finger_box_name,
    reset_to_start,
    start_tip_target,
)
from tests.helpers import SELF_COLLISION_EXPECTED_PAIR, SELF_COLLISION_Q, PeakTracker


# Exact geom counts: panda.xml has 58
# <geom class="visual">; robot collision geoms = 10 link meshes + 1 hand mesh + 4 finger boxes.
N_VISUAL_GEOMS = 58
N_ROBOT_COLLISION_GEOMS = 15

# Self-collision body pairs expected to be active: 55 pairs of 11 robot bodies minus
# same weld (link7-hand), parent-weld filter (link1-2 ... link6-7, link6-hand,
# fingers-hand, fingers-link7), Menagerie exclude (link0-link1), our exclude
# (left_finger-right_finger). Investigate any mismatch before accepting the fixture;
# changes require a documented engine-semantics reason.
EXPECTED_SELF_PAIRS: frozenset[frozenset[str]] = frozenset(
    frozenset(p)
    for p in [
        # link0 (9)
        ("link0", "link2"), ("link0", "link3"), ("link0", "link4"), ("link0", "link5"),
        ("link0", "link6"), ("link0", "link7"), ("link0", "hand"),
        ("link0", "left_finger"), ("link0", "right_finger"),
        # link1 (8)
        ("link1", "link3"), ("link1", "link4"), ("link1", "link5"), ("link1", "link6"),
        ("link1", "link7"), ("link1", "hand"), ("link1", "left_finger"), ("link1", "right_finger"),
        # link2 (7)
        ("link2", "link4"), ("link2", "link5"), ("link2", "link6"), ("link2", "link7"),
        ("link2", "hand"), ("link2", "left_finger"), ("link2", "right_finger"),
        # link3 (6)
        ("link3", "link5"), ("link3", "link6"), ("link3", "link7"), ("link3", "hand"),
        ("link3", "left_finger"), ("link3", "right_finger"),
        # link4 (5)
        ("link4", "link6"), ("link4", "link7"), ("link4", "hand"),
        ("link4", "left_finger"), ("link4", "right_finger"),
        # link5 (4)
        ("link5", "link7"), ("link5", "hand"), ("link5", "left_finger"), ("link5", "right_finger"),
        # link6 (2)
        ("link6", "left_finger"), ("link6", "right_finger"),
    ]
)

# --------------------------------------------------------------------------- helpers


def _min_distance(model, data, geoms, other: int, distmax: float = 1.0) -> float:
    fromto = np.zeros(6)
    return min(min(float(mujoco.mj_geomDistance(model, data, g, other, distmax, fromto)), distmax)
               for g in geoms)


def _cabinet_clearance(scene, data) -> float:
    movable = [g for g in scene.ids.robot_collision_geoms if not scene.model.geom(g).name.startswith("link0_")]
    return _min_distance(scene.model, data, movable, scene.ids.cabinet_geom)


def _finger_counter_clearance(scene, data) -> float:
    return _min_distance(scene.model, data, scene.ids.finger_box_geoms, scene.ids.counter_geom)


def _self_contacts(scene, data):
    return [c for c in classify_contacts(scene.model, data, scene.ids) if c.kind == "self"]


def _kinematic_state(scene, cfg, q_arm):
    data = mujoco.MjData(scene.model)
    reset_to_start(scene.model, data, scene.ids, cfg, q_arm)
    return data


def _rot(axis: str, angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


# --------------------------------------------------------------------------- structure


def test_model_compiles(scene, cfg):
    assert scene.model.opt.timestep == pytest.approx(0.002)
    assert cfg["sim"]["frame_skip"] == 20
    assert scene.model.opt.integrator == mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    assert scene.model.nq == 16  # 7 arm + 2 fingers + 7 slab free joint


def test_geom_counts(scene):
    """Visual geoms keep class defaults; only the intended geoms collide."""
    m, ids = scene.model, scene.ids
    visual = [g for g in range(m.ngeom) if m.geom_group[g] == 2]
    assert len(visual) == N_VISUAL_GEOMS
    for g in visual:
        assert m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0, g
    assert len(ids.robot_collision_geoms) == N_ROBOT_COLLISION_GEOMS
    for finger in FINGER_BODIES:
        bid = m.body(finger).id
        colliding = {m.geom(g).name for g in range(m.ngeom)
                     if m.geom_bodyid[g] == bid and (m.geom_contype[g] or m.geom_conaffinity[g])}
        assert colliding == {finger_box_name(finger, p) for p in FINGER_BOX_PARTS}


def test_self_collision_pairs_match_expected(scene):
    bitmask_pairs, _ = collidable_pairs(scene.model)
    missing = EXPECTED_SELF_PAIRS - bitmask_pairs
    extra = bitmask_pairs - EXPECTED_SELF_PAIRS
    assert not missing and not extra, (
        f"self-collision set mismatch (investigate, do not just edit the list): "
        f"missing={sorted(map(sorted, missing))} extra={sorted(map(sorted, extra))}"
    )
    assert len(bitmask_pairs) == 41


def test_explicit_pairs_whitelist(scene):
    m, ids = scene.model, scene.ids
    _, explicit = collidable_pairs(m)
    expected = {
        frozenset((finger_box_name(f, p), SLAB_GEOM)) for f in FINGER_BODIES for p in FINGER_BOX_PARTS
    }
    expected.add(frozenset((SLAB_GEOM, COUNTER_GEOM)))
    for g in ids.robot_collision_geoms:
        name = m.geom(g).name
        if not name.startswith("link0_"):
            expected.add(frozenset((name, CABINET_GEOM)))
    assert explicit == expected


def test_forbidden_pairs_absent(scene):
    m, ids = scene.model, scene.ids
    bitmask_pairs, explicit = collidable_pairs(m)
    for g in (ids.slab_geom, ids.counter_geom, ids.cabinet_geom):
        assert m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0
    assert frozenset(("left_finger", "right_finger")) not in bitmask_pairs
    robot_names = {m.geom(g).name for g in ids.robot_collision_geoms}
    hand_link7 = {m.geom(g).name for g in ids.hand_collision_geoms + ids.link7_collision_geoms}
    for pair in explicit:
        assert not (COUNTER_GEOM in pair and pair & robot_names), pair
        assert not (SLAB_GEOM in pair and pair & hand_link7), pair


def test_tip_site_midway(scene, cfg):
    data = _kinematic_state(scene, cfg, scene.q0)
    left, right = scene.ids.distal_box_geoms
    mid = 0.5 * (data.geom_xpos[left] + data.geom_xpos[right])
    assert np.linalg.norm(data.site_xpos[scene.ids.tip_site] - mid) < 1e-4


# --------------------------------------------------------------------------- IK


def test_orientation_error_angles():
    """Error norm equals the true angle, including 180 deg."""
    r_cur = hand_target_rotation(0.3)
    assert np.linalg.norm(orientation_error(r_cur, r_cur)) == pytest.approx(0.0, abs=1e-9)
    for axis in ("x", "y", "z"):
        for angle in (np.pi / 2, np.pi):
            r_des = _rot(axis, angle) @ r_cur
            e = orientation_error(r_cur, r_des)
            assert np.linalg.norm(e) == pytest.approx(angle, abs=1e-6), (axis, angle)
    e = orientation_error(r_cur, _rot("z", 0.01) @ r_cur)
    assert e[2] == pytest.approx(0.01, abs=1e-6)


# --------------------------------------------------------------------------- poses


def test_start_pose_clear(scene, cfg):
    t = cfg["scene_checks"]
    min_margin = cfg["init"]["ik"]["min_limit_margin"]
    data = _kinematic_state(scene, cfg, scene.q0)
    tip = data.site_xpos[scene.ids.tip_site]
    cab = _cabinet_clearance(scene, data)
    fc = _finger_counter_clearance(scene, data)
    result = {
        "q0": scene.q0.tolist(), "tip": tip.tolist(), "converged": scene.start.converged,
        "pos_err": scene.start.pos_err, "rot_err": scene.start.rot_err, "ik_iters": scene.start.iters,
        "limit_margin": scene.start.limit_margin, "posture_dist": scene.start.posture_dist,
        "cabinet_clearance": cab, "finger_counter_clearance": fc,
        "self_contacts": [(c.name1, c.name2, c.dist) for c in _self_contacts(scene, data)],
    }
    assert scene.start.converged, result
    assert scene.start.limit_margin >= min_margin, result
    assert abs(tip[2] - cfg["tip"]["height"]) < 1e-3, result
    assert cab >= t["min_cabinet_clearance_start"], result
    assert fc > t["min_finger_counter_clearance"], result
    assert not result["self_contacts"], result


def test_reach(scene, cfg):
    """x-y reach grid: converged, joint-limit margin, no self-contact, no cabinet penetration."""
    rot = hand_target_rotation(float(cfg["tip"]["hand_yaw"]))
    q_post = np.array(cfg["init"]["q_posture"], dtype=float)
    min_margin = cfg["init"]["ik"]["min_limit_margin"]
    min_cab = cfg["scene_checks"]["min_cabinet_clearance_reach"]
    table = {}
    failures = []
    for x in cfg["scene_checks"]["reach_x"]:
        for y in cfg["scene_checks"]["reach_y"]:
            target = np.array([x, y, cfg["tip"]["height"]])
            res = solve_tip_ik(scene.model, scene.ids, target, rot, scene.q0, q_post, cfg["init"]["ik"])
            data = _kinematic_state(scene, cfg, res.q)
            selfc = _self_contacts(scene, data)
            key = f"x{x:.2f}_y{y:+.2f}"
            table[key] = {
                "converged": res.converged, "pos_err": res.pos_err, "rot_err": res.rot_err,
                "limit_margin": res.limit_margin, "posture_dist": res.posture_dist,
                "q": res.q.tolist(), "cabinet_clearance": _cabinet_clearance(scene, data),
                "self_contacts": [(c.name1, c.name2, c.dist) for c in selfc],
            }
            if (not res.converged or res.limit_margin < min_margin or selfc
                    or table[key]["cabinet_clearance"] < min_cab):
                failures.append(key)
    assert not failures, f"reach failed at {failures}: {json.dumps(table, indent=1)}"


# --------------------------------------------------------------------------- overlap / self-collision detection


def test_hand_slab_overlap_detected(scene, cfg):
    data = _kinematic_state(scene, cfg, scene.q0)
    adr = scene.ids.slab_qpos_adr
    data.qpos[adr:adr + 3] = data.xpos[scene.ids.hand_body]  # slab centred in the hand
    mujoco.mj_forward(scene.model, data)
    monitor = OverlapMonitor.from_scene(scene.model, scene.ids, cfg)
    monitor.update(scene.model, data)
    _, events = monitor.flush()
    hand_events = [e for e in events if e.name.startswith("hand_") and e.overlap]
    assert hand_events and all(e.severity == "terminal" for e in hand_events)


def test_finger_counter_overlap_detected(scene, cfg):
    drop = cfg["scene_checks"]["finger_counter_overlap_drop"]
    target = start_tip_target(cfg) - np.array([0.0, 0.0, drop])
    q_post = np.array(cfg["init"]["q_posture"], dtype=float)
    res = solve_tip_ik(scene.model, scene.ids, target,
                       hand_target_rotation(float(cfg["tip"]["hand_yaw"])), scene.q0, q_post, cfg["init"]["ik"])
    assert res.converged
    data = _kinematic_state(scene, cfg, res.q)
    monitor = OverlapMonitor.from_scene(scene.model, scene.ids, cfg)
    monitor.update(scene.model, data)
    _, events = monitor.flush()
    finger_events = [e for e in events if e.name.endswith("|counter") and e.overlap]
    assert finger_events and all(e.severity == "warning" for e in finger_events)


def test_self_collision_detected(scene, cfg):
    expected = frozenset(SELF_COLLISION_EXPECTED_PAIR)
    data = _kinematic_state(scene, cfg, np.array(SELF_COLLISION_Q))
    pairs = {frozenset((c.name1, c.name2)) for c in _self_contacts(scene, data)}
    assert expected in pairs, pairs
    # The lighter refresh used by the check loop must find the same contact.
    data2 = mujoco.MjData(scene.model)
    data2.qpos[:] = data.qpos
    refresh_positions(scene.model, data2)
    pairs2 = {frozenset((c.name1, c.name2)) for c in _self_contacts(scene, data2)}
    assert expected in pairs2, pairs2


# --------------------------------------------------------------------------- dynamics (acceptance)


def _settle(scene, cfg, data, monitor, tracker=None):
    dt_ctrl = scene.model.opt.timestep * cfg["sim"]["frame_skip"]
    reports = []
    for _ in range(int(round(cfg["init"]["settle_time"] / dt_ctrl))):
        reports.append(step_with_checks(scene.model, data, scene.ids, cfg["sim"]["frame_skip"], monitor, tracker))
    return reports


def _problems(reports):
    contacts = sorted({(c.kind, c.name1, c.name2) for r in reports for c in r.unexpected_contacts})
    overlaps = sorted({(e.name, e.severity, round(e.min_dist, 5), e.invalid)
                       for r in reports for e in r.overlap_events})
    return contacts, overlaps


def test_zero_command_stable_10s(scene, cfg):
    """Ten seconds with zero commands leaves the slab stable, without jitter."""
    m, ids = scene.model, scene.ids
    fs = cfg["sim"]["frame_skip"]
    dt_ctrl = m.opt.timestep * fs
    data = mujoco.MjData(m)
    reset_to_start(m, data, ids, cfg, scene.q0)
    monitor = OverlapMonitor.from_scene(m, ids, cfg)
    settle_tracker = PeakTracker(ids, cfg)
    reports = _settle(scene, cfg, data, monitor, settle_tracker)

    sa = ids.slab_qpos_adr
    tip0 = data.site_xpos[ids.tip_site].copy()
    tracker = PeakTracker(ids, cfg, slab0=data.qpos[sa:sa + 3].copy(), tip0=tip0)
    n_meas = int(round((cfg["scene_checks"]["stable_duration"] - cfg["init"]["settle_time"]) / dt_ctrl))
    for _ in range(n_meas):
        reports.append(step_with_checks(m, data, ids, fs, monitor, tracker))
    contacts, overlaps = _problems(reports)
    result = {
        "tip_sag": float(tip0[2] - cfg["tip"]["height"]),  # settled tip z - target
        "tip_after_settle": tip0.tolist(),
        "max_slab_disp": tracker.slab_disp, "max_slab_speed": tracker.slab_speed,
        "max_tip_drift": tracker.tip_drift, "max_arm_qvel": tracker.arm_qvel,
        "max_finger_q": max(settle_tracker.finger_q, tracker.finger_q),
        "settle_max_arm_qvel": settle_tracker.arm_qvel,
        "unexpected_contacts": contacts, "overlap_events": overlaps,
    }
    assert tracker.slab_disp < 5e-4, result
    assert tracker.slab_speed < 1e-3, result
    assert tracker.tip_drift < 1e-3, result
    assert tracker.arm_qvel < 1e-3, result
    assert not contacts and not overlaps, result


def test_scripted_push_moves_slab(scene, cfg):
    """A scripted fingertip push moves the slab without hand-slab contact."""
    m, ids = scene.model, scene.ids
    t = cfg["scene_checks"]
    fs = cfg["sim"]["frame_skip"]
    dt_ctrl = m.opt.timestep * fs
    data = mujoco.MjData(m)
    reset_to_start(m, data, ids, cfg, scene.q0)
    monitor = OverlapMonitor.from_scene(m, ids, cfg)
    reports = _settle(scene, cfg, data, monitor)
    tip_settled = data.site_xpos[ids.tip_site].copy()

    rot = hand_target_rotation(float(cfg["tip"]["hand_yaw"]))
    q_post = np.array(cfg["init"]["q_posture"], dtype=float)
    scratch = mujoco.MjData(m)
    target = start_tip_target(cfg)
    q_cmd = scene.q0.copy()
    sa = ids.slab_qpos_adr
    slab_x0 = float(data.qpos[sa])
    tracker = PeakTracker(ids, cfg)
    max_ik_err = 0.0
    ik_failures = 0
    for _ in range(int(round(t["push_duration"] / dt_ctrl))):
        target = target + np.array([t["push_speed"] * dt_ctrl, 0.0, 0.0])
        res = solve_tip_ik(m, ids, target, rot, q_cmd, q_post, cfg["init"]["ik"], scratch)
        q_cmd = res.q
        max_ik_err = max(max_ik_err, res.pos_err)
        ik_failures += int(not res.converged)
        data.ctrl[ids.arm_actuator_ids] = q_cmd
        data.ctrl[ids.gripper_actuator_id] = cfg["gripper"]["ctrl_closed"]
        reports.append(step_with_checks(m, data, ids, fs, monitor, tracker))
    slab_dx = float(data.qpos[sa]) - slab_x0
    contacts, overlaps = _problems(reports)
    terminal = [o for o in overlaps if o[1] == "terminal"]
    result = {
        "slab_dx": slab_dx, "tip_sag_after_settle": float(tip_settled[2] - cfg["tip"]["height"]),
        "max_tip_height_err": tracker.tip_height_err, "peak_finger_q": tracker.finger_q,
        "max_ik_pos_err": max_ik_err, "ik_failures": ik_failures,
        "unexpected_contacts": contacts, "overlap_events": overlaps,
        "lock_fingers": cfg["gripper"]["lock_fingers"],
    }
    assert slab_dx > t["min_push_displacement"], result
    assert not terminal, result
    assert not contacts, result
    # Decides gripper.lock_fingers; peak at 500 Hz.
    assert tracker.finger_q <= cfg["gripper"]["max_drift"], result
    # Tip height within 3 mm is the tracking criterion: recorded, not asserted.
