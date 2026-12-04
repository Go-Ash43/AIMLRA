"""Shared-core isolation, physics cadence, replay and adapter contracts."""

from __future__ import annotations

import copy

import mujoco
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from env.core import EdgeSlideCore
from env.gym_env import EdgeSlideEnv, OBSERVATION_FIELDS, observation_vector
from env.scene import load_env_config


@pytest.fixture(scope="module")
def core():
    return EdgeSlideCore()


def test_public_state_and_oracle_boundary(core):
    state = core.reset(921)
    forbidden = {"mu", "mass", "com_offset", "actual_com", "mu_eff"}
    assert not forbidden.intersection(state)
    assert not forbidden.intersection(core.true_info()) - {"actual_com"}
    oracle = core.true_info(oracle=True)
    assert oracle["mu"] == core.episode["mu"]
    assert oracle["mass"] == core.episode["mass"]
    assert len(OBSERVATION_FIELDS) == 25
    vector = observation_vector(state, core.cfg["counter"]["x_max"])
    assert vector.shape == (25,) and vector.dtype == np.float32 and np.all(np.isfinite(vector))
    assert state["contact_age"] == pytest.approx(core.dt, abs=1e-10)


def test_reset_and_sensor_sequence_are_reproducible(core):
    trajectories = []
    for _ in range(2):
        core.reset(922)
        rows = []
        for action in ([0.3, 0], [0.2, 0.1], [0, 0]):
            result = core.step(np.asarray(action))
            rows.append((observation_vector(result.state, 0.8), result.reward, result.info))
        trajectories.append(rows)
    for first, second in zip(*trajectories):
        np.testing.assert_array_equal(first[0], second[0])
        assert first[1:] == second[1:]


def test_snapshot_restores_servo_rng_filter_and_contact_history(core):
    core.reset(923)
    for _ in range(4):
        core.step(np.array([0.3, 0]))
    snapshot = core.get_state()
    results = []
    for repeat in range(2):
        if repeat:
            core.set_state(snapshot)
        for _ in range(3):
            transition = core.step(np.array([0.1, 0.04]))
        results.append((core.data.qpos.copy(), core.data.ctrl.copy(),
                        transition.state, transition.reward))
    np.testing.assert_allclose(results[0][0], results[1][0], rtol=0, atol=1e-13)
    np.testing.assert_allclose(results[0][1], results[1][1], rtol=0, atol=1e-13)
    np.testing.assert_allclose(results[0][2]["pose"], results[1][2]["pose"], rtol=0, atol=1e-13)
    assert results[0][2]["contact"] == results[1][2]["contact"]
    assert results[0][3] == pytest.approx(results[1][3], abs=1e-12)


def test_applied_control_and_every_physics_sample_align(core, monkeypatch):
    core.reset(924)
    original_step = mujoco.mj_step
    original_update = core.detector.predictor.update
    applied, observed = [], []

    def record_step(model, data, *args, **kwargs):
        if model is core.model:
            applied.append(data.ctrl[core.ids.arm_actuator_ids].copy())
        return original_step(model, data, *args, **kwargs)

    def record_update(observation, fingers):
        observed.append(observation[26:33].copy())
        return original_update(observation, fingers)

    monkeypatch.setattr(mujoco, "mj_step", record_step)
    monkeypatch.setattr(core.detector.predictor, "update", record_update)
    result = core.step(np.array([0.5, 0]))
    assert len(applied) == len(observed) == core.nsub
    np.testing.assert_array_equal(applied, observed)
    assert result.state["contact_age"] == pytest.approx(core.dt, abs=1e-10)
    assert core.last_record["contact_source_time"] == pytest.approx(result.state["t"] - core.dt)


def test_nominal_rate_limit_and_safety_override(core):
    core.reset(925)
    command = core.limit_command(np.array([1.0, 1.0]))
    assert np.linalg.norm(command) == pytest.approx(core.task["max_acceleration"] * core.control_dt)
    result = core.step(np.array([0.5, 0]), u_applied=np.array([-0.5, 0]))
    assert core.last_record["filter_intervened"]
    np.testing.assert_array_equal(core.last_record["u_applied"], [-0.5, 0])
    assert np.isfinite(result.reward)
    before = core.data.qpos.copy()
    with pytest.raises(ValueError):
        core.step(np.array([np.nan, 0]))
    with pytest.raises(ValueError):
        core.step(np.zeros(2), u_applied=np.array([0.6, 0]))
    np.testing.assert_array_equal(before, core.data.qpos)


def test_transient_fall_is_latched_across_substeps(core, monkeypatch):
    core.reset(926)
    from env import core as core_module
    calls = []

    def transient_fall(*args):
        calls.append(1)
        return len(calls) == 2

    monkeypatch.setattr(core_module, "fall_detected", transient_fall)
    result = core.step(np.zeros(2))
    assert len(calls) == core.nsub
    assert result.terminated and result.info["fell"] and result.info["event"] == "fall"
    with pytest.raises(RuntimeError):
        core.step(np.zeros(2))


def test_timeout_is_truncation_and_gym_action_validation():
    cfg = copy.deepcopy(load_env_config())
    cfg["task"]["max_steps"] = 2
    env = EdgeSlideEnv(cfg)
    env.reset(seed=927)
    with pytest.raises(ValueError):
        env.step(np.array([2.0, 0]))
    _, _, terminated, truncated, _ = env.step(np.zeros(2))
    assert not terminated and not truncated
    _, _, terminated, truncated, info = env.step(np.zeros(2))
    assert not terminated and truncated and info["event"] == "timeout"


def test_gymnasium_checker():
    check_env(EdgeSlideEnv(), skip_render_check=True)
