"""S0 contracts; actual acceptance is measured separately."""

import numpy as np
import pytest

from scripted import ScriptedController, load_config


def public():
    return {"pose": np.array([.5, 0, 0]), "tip_pos": np.array([.3795, 0, .015]),
            "overhang": -.21, "band_target": .04, "contact": False}


def test_approach_push_fixed_deceleration_and_stop_latch():
    s = ScriptedController()
    state = public()
    assert s.act(state)[0] > 0 and s.phase == "approach"
    state["contact"] = True
    assert s.act(state)[0] == pytest.approx(.5) and s.phase == "push"
    state["overhang"] = state["band_target"] - s.config["deceleration_distance"] / 2
    assert s.act(state)[0] == pytest.approx(.25)
    state["overhang"] = .04
    np.testing.assert_array_equal(s.act(state), 0)
    state["overhang"] = -.2
    np.testing.assert_array_equal(s.act(state), 0)
    s.reset()
    assert s.phase == "approach"


def test_lateral_cap_public_boundary_and_input_isolation():
    s = ScriptedController()
    state = public()
    state["tip_pos"][1] = -.1
    original = state["pose"].copy()
    command = s.act(state)
    assert command[1] == .05 and np.linalg.norm(command) <= .5
    np.testing.assert_array_equal(state["pose"], original)
    with pytest.raises(ValueError, match="hidden"):
        s.act({**state, "mu": .1})
