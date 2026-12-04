"""Causal segments, posterior uncertainty and public-state N2 integration contracts."""

import numpy as np
import pytest

from friction_estimator import FrictionConfig, FrictionEstimator
from n2 import AdaptiveCoastFilter


def slide(estimator, mu=.2, contact=False, spin=0., duration=.48):
    for t in np.arange(0, duration + .0001, .04):
        estimator.update({"t": float(t), "velocity": [max(0, .8 - mu * 9.81 * t), 0., spin], "contact": contact})
    estimator.end_stream()


def test_prior_is_conservative_before_any_slide_and_copies_do_not_alias():
    estimator = FrictionEstimator()
    assert estimator.estimate()["mu_hat"] == .05
    assert estimator.estimate()["mu_post_std"] > 0
    prior = estimator.prior.copy()
    slide(estimator)
    np.testing.assert_array_equal(estimator.prior, prior)
    estimator.reset()
    np.testing.assert_array_equal(estimator.posterior, prior)
    assert estimator.estimate()["segments"] == 0


def test_three_disjoint_slides_update_once_each_without_counting_overlapping_windows():
    estimator = FrictionEstimator()
    for index in range(3):
        slide(estimator)
        assert estimator.estimate()["segments"] == index + 1
        assert estimator.estimate()["mu_hat"] <= .2
    estimate = estimator.estimate()
    assert estimate["credible_low"] <= .2 <= estimate["credible_high"]
    assert estimate["information_gain"] > 0
    assert np.isclose(np.sum(estimator.posterior), 1.)


@pytest.mark.parametrize("contact,spin,duration", [(True, 0., .4), (None, 0., .4), (False, 2., .4), (False, 0., .2)])
def test_contact_unknown_spin_and_short_segments_do_not_learn(contact, spin, duration):
    estimator = FrictionEstimator()
    slide(estimator, contact=contact, spin=spin, duration=duration)
    assert estimator.estimate()["segments"] == 0
    np.testing.assert_array_equal(estimator.posterior, estimator.prior)


def test_public_time_and_hidden_parameters_are_checked_before_consumption():
    estimator = FrictionEstimator()
    state = {"t": 0., "velocity": [1., 0., 0.], "contact": False}
    with pytest.raises(ValueError, match="hidden"):
        estimator.update({**state, "mu": .2})
    estimator.update(state)
    with pytest.raises(ValueError, match="increasing"):
        estimator.update(state)
    with pytest.raises(ValueError, match="finite"):
        estimator.update({**state, "t": .04, "velocity": [float("nan"), 0, 0]})


def test_no_fit_while_segment_is_in_progress_or_across_a_missing_sample_gap():
    estimator = FrictionEstimator()
    for t in np.arange(0, .401, .04):
        estimator.update({"t": float(t), "velocity": [.8 - t, 0, 0], "contact": False})
    assert estimator.estimate()["segments"] == 0
    estimator.update({"t": .6, "velocity": [.1, 0, 0], "contact": None})
    assert estimator.estimate()["segments"] == 1
    estimator.end_stream()
    assert estimator.estimate()["segments"] == 1


def test_n2_consumes_effective_estimate_without_mapping_and_retains_qp_interface():
    state = {"t": 0., "pose": np.array([.5, 0., 0.]), "velocity": np.zeros(3),
             "tip_pos": np.array([.4, 0., .015]), "tip_vel": np.zeros(3), "contact": True}
    with AdaptiveCoastFilter() as safety:
        applied, info = safety.filter(state, np.array([.5, 0.]))
        assert info["mu_hat"] == .05
        assert info["mu_post_std"] > 0
        assert info["object_constraint"] is not None
        assert np.linalg.norm(applied) <= .5
        safety.reset()
        assert safety.mu_hat == .05 and safety.estimator.estimate()["segments"] == 0
        with pytest.raises(ValueError, match="oracle"):
            safety.set_oracle_parameters(None)


def test_invalid_configuration_cannot_weaken_the_slide_duration_or_change_support():
    with pytest.raises(ValueError):
        FrictionConfig(minimum_duration=.1)
    with pytest.raises(ValueError):
        FrictionConfig(grid_lower=.01)


def test_startup_trim_does_not_count_toward_required_fitted_duration():
    estimator = FrictionEstimator()
    for t in np.arange(0, .321, .04):
        estimator.update({"t": float(t), "velocity": [.8 - t, 0, 0], "contact": False})
    estimator.end_stream()
    assert not estimator.segments
    assert estimator.rejections[0]["fit_duration"] <= .2 + 1e-12
    np.testing.assert_array_equal(estimator.posterior, estimator.prior)


def test_accepted_fit_reports_both_eligibility_and_fitted_intervals():
    estimator = FrictionEstimator()
    slide(estimator, mu=.1, duration=.6)
    fit = estimator.segments[0]
    assert fit["fit_start"] >= fit["start"] + estimator.config.transient_seconds - 1e-12
    assert fit["fit_duration"] > .2
    assert fit["fit_samples"] < fit["samples"]
    assert fit["posterior_after"]["information_gain"] > .01
