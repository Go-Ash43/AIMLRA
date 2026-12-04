"""Geometry, adopted barrier and nonprivileged estimator contracts."""

from __future__ import annotations

import numpy as np
import pytest

from env.perception import ContactInference, PoseFilter, fingertip_slab_gap
from env.safety import CoastParameters, edge_geometry, fall_detected, h_coast, h_dist, load_coast_parameters


@pytest.mark.parametrize("x,yaw,expected_overhang", [(0.75, 0, 0.04), (0.75, np.pi / 2, 0.01)])
def test_known_geometry_and_projected_com_bound(x, yaw, expected_overhang):
    result = edge_geometry(np.array([x, 0, yaw]), np.array([0.09, 0.06]), 0.8, 0.03)
    assert result["overhang"] == pytest.approx(expected_overhang)
    assert result["d"] == pytest.approx(0.02)
    diagonal = edge_geometry(np.array([x, 0, np.pi / 4]), np.array([0.09, 0.06]), 0.8, 0.03)
    assert diagonal["com_margin"] == pytest.approx(0.03 * np.sqrt(2))


def test_fall_uses_actual_com_not_body_origin():
    assert fall_detected(np.array([0.81, 0, 0.0125]), 0.0125, 0.8, 0.03, 0.005)
    assert not fall_detected(np.array([0.79, 0, 0.0125]), 0.0125, 0.8, 0.03, 0.005)
    assert fall_detected(np.array([0.70, 0, -0.03]), 0.0125, 0.8, 0.03, 0.005)


def test_zero_and_receding_speed_keep_fixed_margin(cfg):
    parameters = load_coast_parameters(cfg)
    expected = h_dist(0.05, 0.005) - parameters.fixed_margin
    assert h_coast(0.05, 0.005, np.zeros(2), 0.1, parameters) == pytest.approx(expected)
    assert h_coast(0.05, 0.005, np.array([-0.5, 0.0]), 0.1, parameters) == pytest.approx(expected)
    assert h_coast(0.05, 0.005, np.zeros(2), 0.1, parameters, use_margin=False) == pytest.approx(0.045)


def test_coast_barrier_matches_adopted_formula(cfg):
    parameters = load_coast_parameters(cfg)
    v = np.array([0.2, 0.1])
    expected = 0.05 - 0.005 - parameters.fixed_margin - 0.2 * parameters.delay - np.linalg.norm(v) * 0.2 / (2 * 0.1 * parameters.g)
    assert h_coast(0.05, 0.005, v, 0.1, parameters) == pytest.approx(expected)
    assert h_coast(0.05, 0.005, v, 0.05, parameters) < expected


@pytest.mark.parametrize("mu", [0, -1, np.nan, np.inf])
def test_invalid_barrier_inputs_fail_closed(mu):
    with pytest.raises(ValueError):
        h_coast(0.1, 0.005, np.array([0.2, 0]), mu, CoastParameters(0.00029, 0.01, 1.5, 0.06, 9.81))


def test_filter_yaw_wrap_covariance_and_copy_isolation(cfg):
    estimator = PoseFilter(cfg["perception"], 0.002)
    estimator.reset(np.array([0.5, 0, np.pi - 0.001]))
    result = estimator.update(np.array([0.5, 0, -np.pi + 0.001]))
    assert abs(result.velocity[2]) < 1
    assert np.allclose(result.covariance, result.covariance.T)
    assert np.linalg.eigvalsh(result.covariance).min() >= 0
    result.pose[:] = 99
    assert np.max(np.abs(estimator.estimate().pose)) < 4


def test_filter_learns_constant_velocity_from_pose_only(cfg):
    estimator = PoseFilter(cfg["perception"], 0.002)
    for t in np.arange(0, 0.5, 0.002):
        result = estimator.update(np.array([0.5 + 0.2 * t, 0, 0]))
    assert result.velocity[0] == pytest.approx(0.2, abs=0.001)
    with pytest.raises(ValueError):
        estimator.update(np.array([np.nan, 0, 0]))


def test_contact_hysteresis_and_geometric_signs(cfg):
    inference = ContactInference(cfg["perception"]["contact"])
    for _ in range(int(cfg["perception"]["contact"]["on_samples"])):
        contact = inference.update(-0.001)
    assert contact
    assert inference.update(0.0015)
    for _ in range(int(cfg["perception"]["contact"]["off_samples"])):
        contact = inference.update(0.01)
    assert not contact
    assert fingertip_slab_gap(np.array([0.3995, 0]), np.array([0.5, 0, 0]), np.array([0.09, 0.06]), 0.0105) == pytest.approx(0)
    with pytest.raises(ValueError):
        inference.update(np.nan)
