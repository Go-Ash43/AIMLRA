"""Slab parameter injection and rigid-body dynamics.

Each test builds its own model because apply_params mutates the model.
"""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from env.params import NominalParams, SlabParams, apply_params, reset_params
from env.scene import build_model, build_spec, load_env_config, reset_to_start, slab_box_inertia

TOL = 1e-9


@pytest.fixture()
def env():
    cfg = load_env_config()
    model, ids = build_model(cfg)
    return cfg, model, ids, NominalParams.capture(model, ids), cfg["params"]["limits"]


def _snapshot(model, ids):
    b, p = ids.slab_body, ids.slab_counter_pair
    return {
        "mass": float(model.body_mass[b]), "inertia": model.body_inertia[b].copy(),
        "ipos": model.body_ipos[b].copy(), "friction": model.pair_friction[p].copy(),
        "subtreemass": float(model.body_subtreemass[b]),
    }


def _assert_snap_equal(a, b):
    for k in a:
        np.testing.assert_allclose(a[k], b[k], atol=0, rtol=0, err_msg=k)


# --------------------------------------------------------------------------- nominal model


def test_fresh_model_has_zero_com_offset(env):
    cfg, model, ids, nominal, _ = env
    b = ids.slab_body
    assert np.all(model.body_ipos[b] == 0.0)
    assert model.body_mass[b] == pytest.approx(cfg["slab"]["mass"])
    np.testing.assert_allclose(model.body_inertia[b],
                               slab_box_inertia(cfg["slab"]["half_size"], cfg["slab"]["mass"]), rtol=1e-12)
    assert np.all(nominal.ipos == 0.0)


# --------------------------------------------------------------------------- apply / reset


def test_apply_sets_fields(env):
    _, model, ids, nominal, limits = env
    p = SlabParams(mu=0.2, mass=1.2, com_offset=(0.02, -0.01))
    apply_params(model, ids, nominal, p, limits)
    b = ids.slab_body
    fr = model.pair_friction[ids.slab_counter_pair]
    assert fr[0] == fr[1] == 0.2
    np.testing.assert_array_equal(fr[2:], nominal.pair_friction[2:])
    assert model.body_mass[b] == 1.2
    np.testing.assert_allclose(model.body_inertia[b], nominal.inertia * 1.2 / nominal.mass, rtol=1e-12)
    np.testing.assert_allclose(model.body_ipos[b], [0.02, -0.01, 0.0], atol=0)
    assert model.body_subtreemass[b] == pytest.approx(1.2)  # mj_setConst ran


def test_no_compounding(env):
    cfg, model, ids, nominal, limits = env
    a = SlabParams(0.1, 0.4, (0.03, 0.03))
    bp = SlabParams(0.5, 1.4, (-0.01, 0.02))
    apply_params(model, ids, nominal, a, limits)
    apply_params(model, ids, nominal, bp, limits)
    fresh, fids = build_model(cfg)
    apply_params(fresh, fids, NominalParams.capture(fresh, fids), bp, limits)
    _assert_snap_equal(_snapshot(model, ids), _snapshot(fresh, fids))


def test_reset_restores_exactly(env):
    _, model, ids, nominal, limits = env
    before = _snapshot(model, ids)
    apply_params(model, ids, nominal, SlabParams(0.6, 0.3, (0.0, 0.03)), limits)
    reset_params(model, ids, nominal)
    _assert_snap_equal(before, _snapshot(model, ids))


@pytest.mark.parametrize("bad", [
    SlabParams(float("nan"), 0.8, (0.0, 0.0)),
    SlabParams(0.3, float("inf"), (0.0, 0.0)),
    SlabParams(0.01, 0.8, (0.0, 0.0)),
    SlabParams(0.3, 2.0, (0.0, 0.0)),
    SlabParams(0.3, 0.8, (0.05, 0.0)),
    SlabParams(0.3, 0.8, (0.0, float("nan"))),
], ids=["nan_mu", "inf_mass", "mu_low", "mass_high", "com_big", "com_nan"])
def test_invalid_params_rejected_before_mutation(env, bad):
    _, model, ids, nominal, limits = env
    before = _snapshot(model, ids)
    with pytest.raises(ValueError):
        apply_params(model, ids, nominal, bad, limits)
    _assert_snap_equal(before, _snapshot(model, ids))


def test_caller_state_untouched_then_reset(env):
    """apply_params never touches the caller's MjData; reset_to_start then sets the episode state."""
    cfg, model, ids, nominal, limits = env
    data = mujoco.MjData(model)
    q_arm = np.array(cfg["init"]["q_posture"]) + 0.05
    reset_to_start(model, data, ids, cfg, q_arm)
    adr = ids.slab_qpos_adr
    data.qpos[adr:adr + 3] = [0.55, 0.12, 0.2]
    data.qvel[:] = 0.01
    mujoco.mj_forward(model, data)
    snap = {k: getattr(data, k).copy() for k in ("qpos", "qvel", "xpos", "xipos", "ctrl")}
    apply_params(model, ids, nominal, SlabParams(0.15, 1.0, (0.01, 0.0)), limits)
    for k, v in snap.items():
        np.testing.assert_array_equal(getattr(data, k), v, err_msg=k)
    reset_to_start(model, data, ids, cfg, q_arm)
    np.testing.assert_array_equal(data.qpos[ids.arm_qpos_adr], q_arm)
    s = cfg["slab"]
    np.testing.assert_allclose(data.qpos[adr:adr + 3], [s["start_xy"][0], s["start_xy"][1], s["half_size"][2]])


# --------------------------------------------------------------------------- COM really moves


@pytest.mark.parametrize("quat", [
    [1.0, 0.0, 0.0, 0.0],
    [np.cos(0.35), 0.0, 0.0, np.sin(0.35)],
    [0.9, 0.3, -0.2, 0.25],
], ids=["identity", "yaw", "tilted"])
def test_world_com_follows_offset(env, quat):
    _, model, ids, nominal, limits = env
    off = np.array([0.02, -0.015, 0.0])
    apply_params(model, ids, nominal, SlabParams(0.35, 0.8, (off[0], off[1])), limits)
    data = mujoco.MjData(model)
    adr = ids.slab_qpos_adr
    q = np.array(quat) / np.linalg.norm(quat)
    data.qpos[adr:adr + 7] = [0.5, 0.1, 0.3, *q]
    mujoco.mj_kinematics(model, data)
    b = ids.slab_body
    expected = data.xpos[b] + data.xmat[b].reshape(3, 3) @ off
    np.testing.assert_allclose(data.xipos[b], expected, atol=1e-12)


def test_dynamics_match_freshly_compiled_offset_model(env):
    """Mass matrix and acceleration under the same wrench match a model compiled with the offset."""
    cfg, model, ids, nominal, limits = env
    mass, off = 1.3, (0.025, -0.02)
    apply_params(model, ids, nominal, SlabParams(nominal.as_params().mu, mass, off), limits)

    spec = build_spec(cfg)
    body = spec.body("slab")
    body.mass = mass
    body.ipos = [off[0], off[1], 0.0]
    body.inertia = slab_box_inertia(cfg["slab"]["half_size"], mass)
    ref = spec.compile()

    def state(m):
        d = mujoco.MjData(m)
        reset_to_start(m, d, ids, cfg, np.array(cfg["init"]["q_posture"]))
        adr, dof = ids.slab_qpos_adr, ids.slab_dof_adr
        q = np.array([0.9, 0.1, 0.2, 0.3])
        d.qpos[adr:adr + 7] = [0.55, 0.15, 0.3, *(q / np.linalg.norm(q))]
        d.qvel[dof:dof + 6] = [0.1, -0.2, 0.05, 0.3, -0.1, 0.2]
        d.xfrc_applied[ids.slab_body] = [1.0, 2.0, -3.0, 0.1, 0.2, -0.3]
        mujoco.mj_forward(m, d)
        full = np.zeros((m.nv, m.nv))
        mujoco.mj_fullM(m, full, d.qM)
        return full, d.qacc.copy()

    m_rt, a_rt = state(model)
    m_ref, a_ref = state(ref)
    np.testing.assert_allclose(m_rt, m_ref, atol=TOL, rtol=0)
    np.testing.assert_allclose(a_rt, a_ref, atol=TOL, rtol=0)
