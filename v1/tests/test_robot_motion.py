"""Causality and privilege isolation for the known-robot predictor."""

import copy

import numpy as np

from env.contact_innovation import innovation_features
from env.robot_motion import acceleration_innovations


def test_streaming_robot_prediction_matches_batch(cfg):
    from env.robot_motion import RobotMotionPredictor

    obs = np.zeros((12, 34))
    obs[:, 12:19] = cfg["init"]["q_posture"]
    obs[:, 26:33] = cfg["init"]["q_posture"]
    fingers = np.zeros((len(obs), 2))
    batch = acceleration_innovations(obs, cfg, fingers)
    predictor = RobotMotionPredictor(cfg)
    streaming = []
    for sample, finger in zip(obs, fingers):
        prediction = predictor.update(sample, finger)
        streaming.append(np.zeros(7) if prediction is None else prediction)
    assert np.array_equal(batch, np.asarray(streaming))


def test_contact_detector_exposes_latency_and_rejects_cadence_mismatch(cfg):
    import pytest
    from env.contact_detector import DelayedContactDetector

    detector = DelayedContactDetector(cfg, 1e-9)
    sample = np.zeros(34)
    sample[12:19] = cfg["init"]["q_posture"]
    sample[26:33] = cfg["init"]["q_posture"]
    assert detector.update(0, sample, np.zeros(2)) is None
    assert detector.update(0.002, sample, np.zeros(2)) is None
    result = detector.update(0.004, sample, np.zeros(2))
    assert result.source_time == 0.002
    assert result.available_time == 0.004
    with pytest.raises(ValueError):
        detector.update(0.01, sample, np.zeros(2))


def test_robot_predictor_ignores_object_and_velocity_diagnostic_columns(cfg):
    obs = np.zeros((12, 34))
    obs[:, 12:19] = cfg["init"]["q_posture"]
    obs[:, 26:33] = cfg["init"]["q_posture"]
    changed = obs.copy()
    changed[:, :12] = 123
    changed[:, 19:26] = 999
    changed[:, 33] = -99
    assert np.allclose(acceleration_innovations(obs, cfg), acceleration_innovations(changed, cfg), atol=1e-12)
    other = copy.deepcopy(cfg)
    other["slab"]["mass"] = 1.2
    other["contact"]["slab_counter_friction"] = 0.1
    assert np.allclose(acceleration_innovations(obs, cfg), acceleration_innovations(obs, other), atol=1e-8)


def test_robot_predictor_does_not_use_future_samples(cfg):
    obs = np.zeros((12, 34))
    obs[:, 12:19] = cfg["init"]["q_posture"]
    obs[:, 26:33] = cfg["init"]["q_posture"]
    changed = obs.copy()
    changed[8:, 12:19] += 0.01
    assert np.array_equal(acceleration_innovations(obs, cfg)[:8], acceleration_innovations(changed, cfg)[:8])


def test_innovation_features_are_causal():
    cfg = {"innovation_scale": 0.001, "motion_event_threshold": 0.001, "event_age_cap": 16,
           "history_lags": [0, 1, 2, 4, 8]}
    rng = np.random.default_rng(10)
    obs, residual = rng.normal(size=(30, 34)), rng.normal(size=(30, 7))
    changed = residual.copy()
    changed[15:] = 100
    first = innovation_features(obs, residual, 0.002, "innovation", cfg)
    second = innovation_features(obs, changed, 0.002, "innovation", cfg)
    assert np.array_equal(first[:15], second[:15])
