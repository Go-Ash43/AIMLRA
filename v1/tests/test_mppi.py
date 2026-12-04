"""Scientific acceptance is measured separately; these test planner contracts."""

import copy

import mujoco
import numpy as np
import pytest

from mppi import MPPI, cost_weights, limit_sequences, load_config


def public():
    return {"pose": np.array([.50, 0, 0]), "velocity": np.zeros(3),
            "tip_pos": np.array([.3895, 0, .015]), "tip_vel": np.zeros(3), "band_target": .04}


def small_config():
    cfg = load_config()
    cfg.update(horizon=5, samples=8, rollout_threads=2)
    return cfg


def test_projection_matches_shipping_limits_and_does_not_alias():
    rng = np.random.default_rng(10)
    raw = rng.normal(size=(8, 25, 2))
    saved = raw.copy()
    previous = np.array([.2, .1])
    limited = limit_sequences(raw, previous, .5, .12)
    assert np.max(np.linalg.norm(limited, axis=-1)) <= .5 + 1e-12
    changes = np.diff(np.concatenate((np.tile(previous, (8, 1, 1)), limited), axis=1), axis=1)
    assert np.max(np.linalg.norm(changes, axis=-1)) <= .12 + 1e-12
    np.testing.assert_array_equal(raw, saved)


def test_parallel_rollout_matches_direct_steps_in_contact():
    with MPPI(small_config()) as controller:
        p = controller.planning
        p.reset(public())
        candidate = limit_sequences(np.tile([.2, 0], (1, 5, 1)), np.zeros(2), .5, .12)
        predicted, valid = controller.predict(candidate)
        assert valid.tolist() == [True]
        for index, command in enumerate(candidate[0]):
            p.step(command)
            direct = np.empty(controller.nstate)
            mujoco.mj_getState(p.model, p.data, direct, mujoco.mjtState.mjSTATE_FULLPHYSICS)
            np.testing.assert_allclose(predicted[0, (index + 1) * p.substeps - 1], direct, rtol=0, atol=1e-11)
        assert p.state()["position"][0] > .5


def test_equal_controller_seeds_reproduce_plans_and_reset_discards_history():
    with MPPI(small_config()) as a, MPPI(small_config()) as b:
        a.reset(720)
        b.reset(720)
        first = a.act(public())
        np.testing.assert_array_equal(first, b.act(public()))
        np.testing.assert_array_equal(a.last_candidates, b.last_candidates)
        saved_plan = a.plan.copy()
        a.act(public(), previous_command=first)
        expected_mean = np.concatenate((saved_plan[1:], saved_plan[-1:]))
        expected = limit_sequences(expected_mean[None], first, .5, .12)
        np.testing.assert_allclose(a.last_candidates[:1], expected, rtol=0, atol=1e-12)
        a.reset(720)
        np.testing.assert_array_equal(a.act(public()), first)
        assert a.last_info["valid_rollouts"] == 8
        assert 1 <= a.last_info["effective_samples"] <= 8 + 1e-12


def test_true_physics_rejected_and_public_input_is_not_mutated():
    with MPPI(small_config()) as p:
        state = public()
        saved = copy.deepcopy(state)
        p.act(state)
        for key in state:
            np.testing.assert_array_equal(state[key], saved[key])
        with pytest.raises(ValueError, match="hidden"):
            p.act({**state, "mu": .1})
        assert p.planning.model.body_mass[p.planning.ids.slab_body] == .8
        with pytest.raises(ValueError, match="finite"):
            p.act({**state, "band_target": float("nan")})
    p.close()
    with pytest.raises(RuntimeError, match="closed"):
        p.act(public())


def test_stable_weights_reject_invalid_batch_and_exclude_bad_samples():
    weights = cost_weights(np.array([1e9, 1e9 + 1, np.inf, np.nan]), .1)
    assert np.all(np.isfinite(weights))
    assert np.sum(weights) == pytest.approx(1)
    assert weights[0] > .999
    np.testing.assert_array_equal(weights[2:], 0)
    with pytest.raises(FloatingPointError):
        cost_weights(np.array([np.inf, np.nan]), .1)


def test_all_invalid_rollouts_raise_without_issuing_a_new_plan(monkeypatch):
    with MPPI(small_config()) as p:
        original = p.predict
        def invalid(candidates):
            physical, valid = original(candidates)
            return physical, np.zeros_like(valid)
        monkeypatch.setattr(p, "predict", invalid)
        with pytest.raises(FloatingPointError, match="invalid"):
            p.act(public())
        assert p.plan is None
        np.testing.assert_array_equal(p.previous_command, 0)


@pytest.mark.parametrize("key,value", [("temperature", 0), ("noise_std", [0, .1]),
                                          ("noise_correlation", 1), ("rollout_threads", 0),
                                          ("samples", 1), ("horizon", True)])
def test_bad_config_fails_before_pool_creation(key, value):
    cfg = small_config()
    cfg[key] = value
    with pytest.raises(ValueError):
        MPPI(cfg)
