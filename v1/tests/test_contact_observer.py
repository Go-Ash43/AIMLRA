"""Causality and input isolation for the extended observer."""

import numpy as np
import pytest

from env.contact_observer import MotionContactObserver, contact_features


@pytest.mark.parametrize("family", ["geometry", "geometry_motion"])
def test_contact_features_never_use_future_samples(family):
    original = np.random.default_rng(1).normal(size=(40, 34))
    changed = original.copy()
    changed[20:] += 100
    features = contact_features(original, 0.002, family, [0, 1, 2, 4, 8])
    assert np.array_equal(features[:20], contact_features(changed, 0.002, family, [0, 1, 2, 4, 8])[:20])


def test_recorded_joint_velocity_cannot_leak_into_features():
    original = np.random.default_rng(2).normal(size=(40, 34))
    changed = original.copy()
    changed[:, 19:26] = 999
    assert np.array_equal(contact_features(original, 0.002, "geometry_motion", [0, 1]),
                          contact_features(changed, 0.002, "geometry_motion", [0, 1]))


def test_streaming_matches_batch_features_after_history_warmup():
    obs = np.random.default_rng(3).normal(size=(40, 34))
    lags = [0, 1, 2, 4, 8]
    features = contact_features(obs, 0.002, "geometry_motion", lags)
    model = {"family": "geometry_motion", "lags": lags, "mean": features.mean(axis=0).tolist(),
             "scale": np.maximum(features.std(axis=0), 1e-8).tolist(),
             "coefficients": np.random.default_rng(4).normal(size=features.shape[1]).tolist(),
             "intercept": 0.1, "feature_clip": 20, "threshold": 0.5}
    observer = MotionContactObserver(model, 0.002)
    from scipy.special import expit
    for index, sample in enumerate(obs):
        _, probability = observer.update(sample)
        if index >= max(lags) + 2:
            norm = np.clip((features[index] - observer.mean) / observer.scale, -20, 20)
            assert probability == pytest.approx(float(expit(norm @ observer.coef + model["intercept"])))
