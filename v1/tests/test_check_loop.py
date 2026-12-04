"""Check-loop tests: substep coverage of overlaps and contacts, NaN fail-safe, distance cap.

The loop recomputes poses and contacts after every physics step. For
an event that first appears at substep `offset` of a control step, a full control step (frame_skip substeps)
must report it and a run of `offset - 1` substeps must not. Offsets: an internal substep
(10, so the control step continues past the event) and the final one (= frame_skip).
Contacts must carry the right state index. A transient overlap that starts and clears
inside one control step must still be reported.
"""

from __future__ import annotations

import copy
from typing import Callable

import mujoco
import numpy as np
import pytest

from env.contacts import ContactScanner, OverlapMonitor, refresh_positions, step_with_checks
from env.scene import reset_to_start
from tests.helpers import SELF_COLLISION_Q

OFFSETS = {"internal": 10, "final": 20}


def _zero_gravity(scene) -> mujoco.MjModel:
    m = copy.deepcopy(scene.model)
    m.opt.gravity[:] = 0.0
    return m


def _glide_initial(scene, cfg, m, dy: float = 0.30, speed: float = 0.5) -> Callable[[], mujoco.MjData]:
    """Slab gliding sideways into the hand, above the fingers; arm held still (gravity off).

    Starts `dy` to the side of the hand and moves toward it at `speed` (m/s)."""
    ids = scene.ids

    def initial() -> mujoco.MjData:
        d = mujoco.MjData(m)
        reset_to_start(m, d, ids, cfg, scene.q0)
        hand = d.xpos[ids.hand_body].copy()
        adr = ids.slab_qpos_adr
        d.qpos[adr:adr + 3] = [hand[0], hand[1] + dy, hand[2] - 0.03]
        d.qvel[ids.slab_dof_adr + 1] = -speed
        mujoco.mj_forward(m, d)
        return d

    return initial


def _servo_initial(scene, cfg, m) -> Callable[[], mujoco.MjData]:
    """Arm at the start pose, servo targets at the self-collision fixture (gravity off)."""
    ids = scene.ids

    def initial() -> mujoco.MjData:
        d = mujoco.MjData(m)
        reset_to_start(m, d, ids, cfg, scene.q0)
        d.ctrl[ids.arm_actuator_ids] = np.array(SELF_COLLISION_Q)
        mujoco.mj_forward(m, d)
        return d

    return initial


def _probe_first(m, initial, predicate, max_steps: int = 3000) -> int | None:
    """First substep k (state after step k) where `predicate(m, d)` holds."""
    d = initial()
    for k in range(1, max_steps + 1):
        mujoco.mj_step(m, d)
        refresh_positions(m, d)
        if predicate(m, d):
            return k
    return None


def _hand_overlap(monitor):
    hand_pairs = [p for p in monitor.pairs if p.name.startswith("hand_")]
    fromto = np.zeros(6)

    def pred(m, d) -> bool:
        return min(mujoco.mj_geomDistance(m, d, p.geom1, p.geom2, 0.05, fromto) for p in hand_pairs) < 0.0

    return pred


def _unexpected_contact(scene):
    def pred(m, d) -> bool:
        return bool(ContactScanner(m, scene.ids).unexpected(d, state_index=0))

    return pred


def _one_control_step(scene, cfg, m, initial, start_step: int, nstep: int):
    """Replay to `start_step`, then run one control step of `nstep` substeps."""
    d = initial()
    for _ in range(start_step):
        mujoco.mj_step(m, d)
    refresh_positions(m, d)
    monitor = OverlapMonitor.from_scene(m, scene.ids, cfg)
    return step_with_checks(m, d, scene.ids, nstep, monitor)


# --------------------------------------------------------------------------- overlaps


@pytest.mark.parametrize("where", list(OFFSETS))
def test_overlap_detected_at_substep(scene, cfg, where):
    """A hand-slab overlap first reached at an internal / the final substep is reported by a
    full control step."""
    offset = OFFSETS[where]
    fs = int(cfg["sim"]["frame_skip"])
    m = _zero_gravity(scene)
    initial = _glide_initial(scene, cfg, m)
    k_star = _probe_first(m, initial, _hand_overlap(OverlapMonitor.from_scene(m, scene.ids, cfg)))
    assert k_star is not None and k_star > offset, k_star
    hit = _one_control_step(scene, cfg, m, initial, k_star - offset, fs)
    miss = _one_control_step(scene, cfg, m, initial, k_star - offset, offset - 1)
    assert any(e.overlap and e.name.startswith("hand_") for e in hit.overlap_events), hit
    assert not any(e.overlap and e.name.startswith("hand_") for e in miss.overlap_events), miss
    assert hit.link_collision


def test_transient_overlap_latched(scene, cfg):
    """An overlap that starts and clears inside one control step is still reported.

    The slab crosses the hand fast (20 m/s, 4 cm per substep; slab 12 cm + hand ~20 cm wide
    gives roughly 8 overlapping substeps). The control step is placed so the overlap starts
    at substep 5 and has cleared before the final state, so a final-state-only check would
    miss it. Onset and clearing are found by probing.
    """
    fs = int(cfg["sim"]["frame_skip"])
    onset = 5
    m = _zero_gravity(scene)
    initial = _glide_initial(scene, cfg, m, dy=0.80, speed=20.0)
    pred = _hand_overlap(OverlapMonitor.from_scene(m, scene.ids, cfg))
    k_on = _probe_first(m, initial, pred)
    assert k_on is not None and k_on > onset, k_on
    d = initial()
    k_off = None
    for k in range(1, k_on + fs + 1):
        mujoco.mj_step(m, d)
        refresh_positions(m, d)
        if k > k_on and not pred(m, d):
            k_off = k
            break
    assert k_off is not None and (k_off - k_on) + onset < fs, (k_on, k_off)

    d = initial()
    for _ in range(k_on - onset):
        mujoco.mj_step(m, d)
    refresh_positions(m, d)
    monitor = OverlapMonitor.from_scene(m, scene.ids, cfg)
    report = step_with_checks(m, d, scene.ids, fs, monitor)
    assert not pred(m, d), "overlap should have cleared by the final state"
    assert any(e.overlap and e.name.startswith("hand_") for e in report.overlap_events), report
    assert report.link_collision


# --------------------------------------------------------------------------- physical contacts


@pytest.mark.parametrize("where", list(OFFSETS))
def test_contact_detected_at_substep(scene, cfg, where):
    """A self/cabinet contact first reached at an internal / the final substep is reported
    with the correct state index and kind by a full control step."""
    offset = OFFSETS[where]
    fs = int(cfg["sim"]["frame_skip"])
    m = _zero_gravity(scene)
    initial = _servo_initial(scene, cfg, m)
    k_star = _probe_first(m, initial, _unexpected_contact(scene))
    assert k_star is not None and k_star > offset, k_star
    hit = _one_control_step(scene, cfg, m, initial, k_star - offset, fs)
    miss = _one_control_step(scene, cfg, m, initial, k_star - offset, offset - 1)
    assert hit.unexpected_contacts, hit
    assert min(c.state_index for c in hit.unexpected_contacts) == offset
    assert all(c.kind in ("self", "cabinet") for c in hit.unexpected_contacts), hit.unexpected_contacts
    assert hit.link_collision
    assert not miss.unexpected_contacts, miss.unexpected_contacts


# --------------------------------------------------------------------------- NaN fail-safe / cap


def test_nan_distance_is_terminal(scene, cfg):
    """A NaN distance becomes an invalid, terminal event, never a warning."""
    monitor = OverlapMonitor.from_scene(scene.model, scene.ids, cfg)
    warning_pair = next(p for p in monitor.pairs if p.severity == "warning")
    dists = {p.name: monitor.distmax for p in monitor.pairs}
    dists[warning_pair.name] = float("nan")
    monitor.record(dists)
    _, events = monitor.flush()
    (event,) = [e for e in events if e.name == warning_pair.name]
    assert event.invalid and event.severity == "terminal"


def test_far_distance_capped(scene, cfg):
    """Far-distance sentinels (e.g. DBL_MAX) are capped at distmax; negatives are kept."""
    monitor = OverlapMonitor.from_scene(scene.model, scene.ids, cfg)
    assert monitor._capped(1.7976931348623157e308) == monitor.distmax
    assert monitor._capped(-0.01) == -0.01
    assert np.isnan(monitor._capped(float("nan")))
