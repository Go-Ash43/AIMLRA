"""Episode reproducibility, geometric rejection and frozen input loading."""

from __future__ import annotations

import copy

import pytest

from env.episodes import (FROZEN_SPLITS, EpisodeSampler, episode_rng, load_episode_config,
                          load_frozen)


@pytest.fixture(scope="module")
def sampler():
    return EpisodeSampler()


def test_deterministic_sampling_with_checked_poses(sampler):
    first = sampler.make_episode(42, "train")
    assert first == sampler.make_episode(42, "train")
    assert first["reachability"]["valid"]
    assert {row["pose"] for row in first["reachability"]["poses"]} == {
        "start", "goal_low", "goal_high"}
    assert all(row["joint_limit_margin"] >= 0.15 for row in first["reachability"]["poses"])
    assert first["reachability"]["poses"][0]["cabinet_clearance"] >= 0.02
    assert first["perception_seed"] != first["controller_seed"]


def test_geometry_retry_does_not_resample_hidden_physics(sampler, monkeypatch):
    baseline = sampler.make_episode(43, "train")
    original = sampler.reachability
    calls = []

    def reject_once(episode):
        calls.append(1)
        return {"valid": False, "poses": []} if len(calls) == 1 else original(episode)

    monkeypatch.setattr(sampler, "reachability", reject_once)
    retry = sampler.make_episode(43, "train")
    assert retry["reachability"]["attempts"] >= 2
    for key in ("mu", "mass", "com_offset", "perception_seed", "controller_seed"):
        assert retry[key] == baseline[key]
    assert retry["slab_start_pose"] != baseline["slab_start_pose"]


def test_unreachable_geometry_is_refused(sampler, monkeypatch):
    monkeypatch.setattr(sampler, "reachability", lambda episode: {"valid": False})
    monkeypatch.setitem(sampler.design, "max_geometry_attempts", 2)
    with pytest.raises(RuntimeError, match="no reachable geometry"):
        sampler.make_episode(44, "train")


def test_reachability_does_not_use_actual_object_parameters(sampler):
    first = sampler.make_episode(45, "train")
    changed = copy.deepcopy(first)
    changed.update(mu=0.05, mass=1.5, com_offset=[0.03, -0.03])
    assert sampler.reachability(first) == sampler.reachability(changed)


def test_rng_namespaces_and_seed_validation():
    design = load_episode_config()
    values = [episode_rng(2, split, "physics", design).random() for split in design["splits"]]
    assert len(set(values)) == 4
    with pytest.raises(ValueError):
        episode_rng(-1, "train", "physics", design)
    with pytest.raises(ValueError):
        episode_rng(1, "unknown", "physics", design)


def test_missing_frozen_file_is_never_generated(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_frozen("val", tmp_path)
    assert not list(tmp_path.iterdir())
