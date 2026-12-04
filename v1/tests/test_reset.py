"""Stationary resets must satisfy the QP geometry without pre-pushing the slab."""

import copy

import numpy as np
import pytest

from env.core import EdgeSlideCore


@pytest.fixture(scope="module")
def core():
    return EdgeSlideCore()


@pytest.mark.parametrize("pose,height", [
    ([0.48, -0.06, 0.0], 0.66), ([0.48, 0.06, 0.0], 0.66),
    ([0.52, 0.0, 0.0], 0.72), ([0.55, 0.06, 0.0], 0.80),
])
def test_zero_command_does_not_pre_push_object(core, pose, height):
    episode = copy.deepcopy(core.sampler.make_episode(12001, "train"))
    episode.update(slab_start_pose=pose, cabinet_height=height)
    core.reset(episode=episode)
    assert core.reset_audit["min_sphere_clearance"] >= 0.02 - 1e-7
    before = core.true_info()["pose"][:2]
    np.testing.assert_allclose(before, pose[:2], rtol=0, atol=core.task["reset_slab_displacement_max"])
    for _ in range(10):
        result = core.step(np.zeros(2))
        assert not result.terminated
    np.testing.assert_allclose(core.true_info()["pose"][:2], before, rtol=0,
                               atol=core.task["reset_slab_displacement_max"])
