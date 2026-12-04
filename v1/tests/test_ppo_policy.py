"""Meaningful checkpoint/normalization, public history and export-loader contracts."""

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from env.gym_env import EdgeSlideEnv
from env.history import HistoryWrapper
from env.observation import OBS_SPEC_PATH
from env.scene import REPO_ROOT
from policy_bundle import create_placeholder, package_pair
from run_io import environment_digest, sha256_file
from ppo_policy import PPOPolicy, PublicPolicyInput, load_policy


@pytest.fixture
def bundle(tmp_path):
    config = yaml.safe_load((REPO_ROOT / "configs/policy.yaml").read_text())["placeholder"]
    observations = np.random.default_rng(512100).normal(2, 3, (12, 25)).astype(np.float32)
    path = tmp_path / "policy"
    expected = create_placeholder(path, config, observations)
    return path, observations, expected


def test_checkpoint_roundtrip_uses_nontrivial_saved_statistics_without_updates(bundle):
    path, observations, expected = bundle
    with PPOPolicy(path) as policy:
        mean, var, count = policy.normalization.obs_rms.mean.copy(), policy.normalization.obs_rms.var.copy(), policy.normalization.obs_rms.count
        assert not np.allclose(mean, 0) and not np.allclose(var, 1)
        actual = np.array([policy.act(obs) / policy.action_scale for obs in observations[:3]])
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(policy.act(observations[0]), policy.act(observations[0]))
        np.testing.assert_array_equal(policy.normalization.obs_rms.mean, mean)
        np.testing.assert_array_equal(policy.normalization.obs_rms.var, var)
        assert policy.normalization.obs_rms.count == count
        assert policy.model.num_timesteps == 0
        assert policy.normalization.training is False and policy.normalization.norm_reward is False
        for bad in (np.zeros(24), np.full(25, np.nan), np.zeros((1, 25))):
            with pytest.raises(ValueError, match="observation"):
                policy.act(bad)


def test_bundle_rejects_wrong_contract_and_modified_checkpoint(bundle):
    path, _, _ = bundle
    manifest = path / "bundle.json"
    original = json.loads(manifest.read_text())
    changed = {**original, "observation_spec_sha256": "wrong"}
    manifest.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="observation spec"):
        PPOPolicy(path)
    manifest.write_text(json.dumps(original))
    with (path / "policy.zip").open("ab") as handle:
        handle.write(b"changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        PPOPolicy(path)


def test_existing_pair_packages_into_a_new_one_path_bundle_without_training(bundle, tmp_path):
    path, observations, expected = bundle
    target = tmp_path / "packaged"
    package_pair(path / "policy.zip", path / "vecnormalize.pkl", target, 0)
    with load_policy(target) as policy:
        np.testing.assert_array_equal(policy.act(observations[0]) / .5, expected[0])
        assert policy.model.num_timesteps == 0
    with pytest.raises(FileExistsError):
        package_pair(path / "policy.zip", path / "vecnormalize.pkl", target, 0)


def test_same_shape_checkpoint_with_wrong_history_contract_is_rejected(bundle):
    path, _, _ = bundle
    manifest = path / "bundle.json"
    meta = json.loads(manifest.read_text())
    meta["history_length"] = 2
    manifest.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="shape"):
        PPOPolicy(path)


def test_history_matches_frozen_wrapper_and_resets_without_terminal_leakage():
    raw = EdgeSlideEnv()
    wrapped = HistoryWrapper(raw, k=3)
    adapter = PublicPolicyInput(3)
    env_obs, _ = wrapped.reset(seed=612100)
    state = raw.core.observed_state()
    np.testing.assert_array_equal(adapter.observation(state), env_obs)
    action = np.array([.2, -.1], np.float32)
    adapter._previous_action = action.copy()
    env_obs, _, _, _, _ = wrapped.step(action)
    np.testing.assert_array_equal(adapter.observation(raw.core.observed_state()), env_obs)
    with pytest.raises(ValueError, match="increasing"):
        adapter.observation(raw.core.observed_state())
    adapter.reset()
    env_obs, _ = wrapped.reset(seed=612100)
    np.testing.assert_array_equal(adapter.observation(raw.core.observed_state()), env_obs)
    adapter.reset()
    with pytest.raises(ValueError, match="hidden"):
        adapter.observation({**state, "mu": .2})
    wrapped.close()


def numpy_export(path, *, untrained=True, history_length=0):
    size = 25 if history_length == 0 else history_length * 27
    rng = np.random.default_rng(712100)
    arrays = {"obs_mean": rng.normal(0, .2, size).astype(np.float32), "obs_var": np.full(size, 2., np.float32),
              "w_0": rng.normal(0, .1, (size, 8)).astype(np.float32), "b_0": np.zeros(8, np.float32),
              "w_1": rng.normal(0, .1, (8, 2)).astype(np.float32), "b_1": np.zeros(2, np.float32)}
    meta = {"schema_version": 1, "backend": "numpy_tanh_mlp", "untrained": untrained,
            "variant": "B3h" if history_length else "B3", "training_seed": 712100,
            "history_length": history_length, "network_sizes": [size, 8, 2], "epsilon": 1e-8,
            "clip_obs": 10., "action_scale": .5,
            "observation_spec_sha256": sha256_file(OBS_SPEC_PATH),
            "history_config_sha256": sha256_file(REPO_ROOT / "configs/history.yaml"),
            "environment_sha256": environment_digest()}
    np.savez_compressed(path, metadata_json=json.dumps(meta), **arrays)
    return arrays


@pytest.mark.parametrize("history_length", [0, 2])
def test_numpy_export_forward_matches_torch_on_100_observations(tmp_path, history_length):
    import torch
    path = tmp_path / "actor.npz"
    arrays = numpy_export(path, history_length=history_length)
    with load_policy(path) as policy:
        observations = np.random.default_rng(812100).normal(0, 2, (100, policy.observation_size)).astype(np.float32)
        x = torch.from_numpy(observations)
        x = torch.clamp((x - torch.from_numpy(arrays["obs_mean"])) / torch.sqrt(torch.from_numpy(arrays["obs_var"]) + 1e-8), -10, 10)
        for i in (0, 1):
            x = torch.tanh(x @ torch.from_numpy(arrays[f"w_{i}"]) + torch.from_numpy(arrays[f"b_{i}"]))
        actual = np.array([policy.act(obs) for obs in observations])
        np.testing.assert_allclose(actual, x.numpy() * .5, rtol=0, atol=1e-6)
        # CPU Torch comparison does not substitute for the required JAX export parity.


def test_trained_numpy_export_requires_passing_export_bound_jax_evidence(tmp_path):
    path = tmp_path / "trained.npz"
    numpy_export(path, untrained=False)
    with pytest.raises(ValueError, match="export parity"):
        load_policy(path)
