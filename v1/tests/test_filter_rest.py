"""Rest certificates must reject unfinished coasting and unsafe intermediate paths."""

import numpy as np
import pytest

from filters import SafetyFilter


class Predictions:
    def __init__(self, kind):
        self.kind = kind
        self.planning = type("Cadence", (), {"dt": .01})()

    def predict(self, state, candidates, previous, rest):
        assert rest
        n = len(candidates)
        clearance = np.full((n, 200), .03)
        velocity = np.zeros((n, 200, 2))
        fallen = np.zeros(n, dtype=bool)
        if self.kind == "unfinished":
            velocity[:, -8:, 0] = .05
        elif self.kind == "unsafe_path":
            clearance[:, :10] = -.001
        elif self.kind == "fallen":
            fallen[:] = True
        return clearance, velocity, np.ones(n, dtype=bool), fallen

    def close(self):
        pass


@pytest.mark.parametrize("kind,expected_safe", [("safe", True), ("unfinished", False), ("unsafe_path", False), ("fallen", False)])
def test_rest_does_not_confuse_safe_endpoint_with_completed_safe_stop(kind, expected_safe):
    state = {"pose": np.array([.74, 0., 0.]), "velocity": np.array([.3, 0., 0.]),
             "tip_pos": np.array([.6395, 0., .015]), "tip_vel": np.array([.3, 0., 0.]), "contact": True}
    with SafetyFilter("rest") as f:
        f._pool = Predictions(kind)
        applied, info = f.filter(state, [.3, 0.])
        assert np.all(np.isfinite(applied))
        assert info["status"] == ("sampled_safe" if expected_safe else "no_safe_candidate")
        assert (info["safe_candidates"] > 0) == expected_safe
