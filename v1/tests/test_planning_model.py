"""Contracts for reduced dynamics; scientific trajectory gate is separate."""

import numpy as np
import pytest
import mujoco

from env.params import SlabParams
from planning_model import PlanningModel, load_config


def public():
    return {"pose": np.array([0.5, 0, 0]), "velocity": np.zeros(3),
            "tip_pos": np.array([0.3, 0.2, 0.015]), "tip_vel": np.zeros(3)}


def test_free_lag_has_physical_time_constant():
    p = PlanningModel()
    p.reset(public())
    for index in range(1, 6):
        state = p.step([0.1, 0])
        expected = 0.1 * (1 - np.exp(-index * 0.04 / p.tau))
        assert state["tip_vel"][0] == pytest.approx(expected, abs=1e-12)
        assert state["t"] == pytest.approx(index * 0.04, abs=1e-12)
        assert state["tip_pos"][2] == 0.015
    assert p.model.opt.timestep == 0.01
    assert p.model.nq == 9 and p.model.nv == 8


def test_geometry_and_explicit_contacts():
    p = PlanningModel()
    np.testing.assert_array_equal(p.model.geom("pusher").size, [0.0105, 0.011, 0.009])
    assert p.model.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC
    assert p.model.npair == 2
    np.testing.assert_array_equal(p.model.geom_contype, 0)
    np.testing.assert_array_equal(p.model.pair_friction[p.model.pair("pair_pusher_slab").id],
                                  [0.5, 0.5, 0.005, 0.0001, 0.0001])


def test_oracle_boundary_and_nominal_reset_do_not_compound():
    p = PlanningModel()
    truth = SlabParams(0.12, 1.2, (0.02, -0.01))
    with pytest.raises(ValueError, match="oracle"):
        p.reset(public(), parameters=truth)
    p.reset(public(), oracle=True, parameters=truth)
    assert p.model.body_mass[p.ids.slab_body] == 1.2
    np.testing.assert_array_equal(p.model.body_ipos[p.ids.slab_body], [0.02, -0.01, 0])
    for _ in range(2):
        p.reset(public())
        assert p.model.pair_friction[p.ids.slab_counter_pair, 0] == 0.35
        assert p.model.body_mass[p.ids.slab_body] == 0.8
        np.testing.assert_array_equal(p.model.body_ipos[p.ids.slab_body], 0)
    with pytest.raises(ValueError, match="hidden"):
        p.reset({**public(), "mu": 0.1}, oracle=True)


def test_rate_limit_at_control_period_and_planar_speed_cap():
    p = PlanningModel()
    p.reset(public())
    for index in range(1, 7):
        state = p.step([10, 10])
        assert np.linalg.norm(state["command"]) == pytest.approx(min(index * 0.12, 0.5))
    before = state["command"]
    after = p.step([-10, 0])["command"]
    assert np.linalg.norm(after - before) == pytest.approx(0.12)


def test_snapshot_includes_oracle_physics_and_rate_history():
    p = PlanningModel()
    p.reset(public(), oracle=True, parameters=SlabParams(0.1, 0.4, (0.01, 0)))
    p.step([0.2, 0])
    saved = p.get_state()
    expected = p.step([-0.2, 0])
    p.reset(public())
    p.set_state(saved)
    actual = p.step([-0.2, 0])
    for key in expected:
        np.testing.assert_allclose(actual[key], expected[key], rtol=0, atol=1e-12)
    saved["physical"][:] = 0
    assert np.any(p.data.qpos)


def test_pusher_transfers_momentum_to_slab_and_repeats():
    p = PlanningModel()
    state = public()
    state["tip_pos"][:2] = [0.3895, 0]
    results = []
    for _ in range(2):
        p.reset(state)
        for _ in range(25):
            final = p.step([0.1, 0])
        results.append(final["position"])
    assert results[0][0] > 0.56
    np.testing.assert_array_equal(*results)


@pytest.mark.parametrize("field,value", [("timestep", 0), ("tau_override", -1),
                                         ("pusher_mass", float("nan")), ("timestep", 0.013)])
def test_bad_config_rejected(field, value):
    cfg = load_config()
    cfg[field] = value
    with pytest.raises(ValueError):
        PlanningModel(cfg)


def test_inputs_and_returned_state_are_isolated():
    p = PlanningModel()
    with pytest.raises(RuntimeError):
        p.step([0, 0])
    s = public()
    result = p.reset(s)
    result["pose"][:] = 100
    s["pose"][:] = 200
    assert p.state()["pose"][0] == 0.5
    before = p.get_state()
    with pytest.raises(ValueError):
        p.step([np.nan, 0])
    np.testing.assert_array_equal(p.get_state()["physical"], before["physical"])
