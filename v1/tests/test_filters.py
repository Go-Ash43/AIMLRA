"""Mathematical, interface and prediction/QP contracts."""

import mujoco
import numpy as np
import pytest

from env.core import EdgeSlideCore
from env.episodes import load_frozen
from env.params import SlabParams
from env.safety import h_coast
from filters import SafetyFilter, _PredictionPool, choose_candidate, coast_bound, load_config, project_command


def public(x=.25, speed=0.):
    return {"pose": np.array([x, 0, 0]), "velocity": np.array([speed, 0., 0.]),
            "tip_pos": np.array([x - .1005, 0., .015]), "tip_vel": np.array([speed, 0., 0.]), "contact": True}


@pytest.mark.parametrize("mode", SafetyFilter.MODES)
def test_filters_pass_through_far_from_edge_exactly(mode):
    with SafetyFilter(mode, oracle=mode == "oracle") as f:
        if mode == "oracle":
            f.set_oracle_parameters(SlabParams(.2, .8, (0., 0.)))
        command = np.array([.2, -.03])
        actual, info = f.filter(public(), command)
        np.testing.assert_array_equal(actual, command)
        assert not info["intervened"] and info["object_constraint"] is None


@pytest.mark.parametrize("mu", [.06, .15, .35, .6])
def test_linear_coast_boundary_matches_full_adopted_h_with_fixed_margin(mu):
    with SafetyFilter() as f:
        speed = .4
        d = f.delta + f.parameters.fixed_margin + .03
        bound = coast_bound(d, f.delta, speed, mu, f.parameters)
        assert 0 < bound < speed
        velocity = np.array([bound, np.sqrt(speed ** 2 - bound ** 2)])
        assert h_coast(d, f.delta, velocity, mu, f.parameters) == pytest.approx(0., abs=1e-12)
        velocity[0] += .001
        assert h_coast(d, f.delta, velocity, mu, f.parameters) < 0
        assert coast_bound(f.delta - .001, f.delta, speed, mu, f.parameters) < 0
        assert h_coast(f.delta, f.delta, np.zeros(2), mu, f.parameters) < 0


def test_projection_negative_bounds_and_speed_ball_infeasibility_are_not_hidden():
    applied, feasible = project_command([.4, .3], -.4, .5)
    np.testing.assert_allclose(applied, [-.4, .3], atol=1e-12)
    assert feasible
    applied, feasible = project_command([.4, .3], -.6, .5)
    assert not feasible
    np.testing.assert_array_equal(applied, [-.5, 0])
    with SafetyFilter() as f:
        applied, info = f.filter(public(.81), [.4, 0])
        assert info["bound"] < 0 and info["object_constraint"].bound < 0
        assert info["status"] == "below_fixed_margin"


def test_candidate_selection_retains_nominal_and_explicitly_reports_no_safe_candidate():
    candidates = np.array([[.4, 0.], [.2, 0.], [0., 0.]])
    index, safe = choose_candidate(candidates, candidates[0], [.2, .3, .4], [True, True, True])
    assert index == 0 and safe
    index, safe = choose_candidate(candidates, candidates[0], [-.3, -.1, -.1], [False, False, False])
    assert index == 1 and not safe
    with pytest.raises(FloatingPointError):
        choose_candidate(candidates, candidates[0], [np.nan, -np.inf, np.inf], [False] * 3)


def test_oracle_explicit_boundary_episode_reset_and_public_truth_rejection():
    with pytest.raises(ValueError, match="explicit"):
        SafetyFilter("oracle")
    with SafetyFilter("coast") as ordinary:
        with pytest.raises(ValueError, match="oracle"):
            ordinary.set_oracle_parameters(SlabParams(.15, .8, (0., 0.)))
        with pytest.raises(ValueError, match="hidden"):
            ordinary.filter({**public(), "mu": .15}, [.1, 0])
    with SafetyFilter("oracle", oracle=True) as f:
        with pytest.raises(ValueError, match="configured"):
            f.filter(public(), [.1, 0])
        f.set_oracle_parameters(SlabParams(.15, .8, (0., 0.)))
        f.filter(public(), [.1, 0])
        f.reset()
        with pytest.raises(ValueError, match="configured"):
            f.filter(public(), [.1, 0])


def test_no_contact_cannot_claim_control_of_already_unsafe_object():
    with SafetyFilter() as f:
        state = public(.76, .5)
        state["tip_pos"][0] -= .1
        state["contact"] = False
        command = np.array([.1, 0.])
        applied, info = f.filter(state, command)
        np.testing.assert_array_equal(command, applied)
        assert info["uncontrollable"] and info["status"] == "separated_no_object_authority"
        assert info["object_constraint"] is None


def test_predicted_emergency_command_matches_unlimited_first_interval_direct_physics():
    cfg = load_config()
    pool = _PredictionPool(cfg, .05)
    state = public(.5, .4)
    state["tip_pos"][1] = .2
    try:
        clearance, velocity, valid, fell = pool.predict(state, np.array([[-.2, 0.]]), np.array([.4, 0.]), False)
        assert valid[0] and not fell[0]
        p = pool.planning
        p.reset(state, previous_command=[.4, 0.])
        p.data.ctrl[:] = [-.2, 0.]
        for _ in range(p.substeps):
            mujoco.mj_step(p.model, p.data)
        np.testing.assert_allclose(velocity[0, -1], p.data.qvel[p.ids.slab_dof:p.ids.slab_dof + 2], atol=1e-12)
    finally:
        pool.close()


def test_existing_arm_qp_enforces_object_bound_or_reports_the_required_slack():
    core = EdgeSlideCore()
    core.reset(episode=load_frozen("val")[6])
    with SafetyFilter("distance") as f:
        state = core.observed_state()
        # A real existing QP bound, independently chosen to require retreat.
        from env.arm_qp import ObjectConstraint
        bound = -.03
        result = core.arm.step(core.data, np.array([.3, 0.]), ObjectConstraint(np.array([1., 0.]), bound))
        assert result.tip_vel_cmd[0] <= bound + result.slack_obj + 1e-7
        assert result.slack_obj >= 0
