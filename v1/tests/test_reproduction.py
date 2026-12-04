"""Imported checkpoints and full-precision scientific comparison contracts."""

import json
import numpy as np
import pytest

from env.scene import REPO_ROOT, load_env_config
from ppo_policy import PPOPolicy
from reproduce import common
from run_io import sha256_file


@pytest.mark.parametrize('seed', [12100, 12101, 12102])
def test_original_checkpoint_pair_is_preserved_and_inference_is_frozen(seed):
    root = REPO_ROOT / 'policies' / f'seed_{seed}'
    metadata = json.loads((root / 'bundle.json').read_text())
    original = metadata['reference_checkpoint']['final_pair']
    assert sha256_file(root / 'policy.zip') == original['policy_sha256']
    assert sha256_file(root / 'vecnormalize.pkl') == original['normalization_sha256']
    with PPOPolicy(root) as policy:
        assert policy.model.num_timesteps == original['timesteps'] >= 2_000_000
        assert policy.metadata['policy_seed'] == seed
        assert not policy.normalization.training and not policy.normalization.norm_reward
        observation = np.zeros(policy.observation_size, dtype=np.float32)
        np.testing.assert_array_equal(policy.act(observation), policy.act(observation))


def test_earlier_friction_calibration_keeps_its_original_scene_configuration():
    reference = common.read_reference('calibration_elliptic')
    assert reference['scene_config']['gripper']['lock_fingers'] is False
    assert load_env_config()['gripper']['lock_fingers'] is True


def test_timing_changes_are_allowed_but_any_physics_difference_is_rejected(tmp_path, monkeypatch):
    position = np.array([.2, .3], dtype=np.float64)
    expected = {'episodes': [], 'tables': [], 'trajectories': {'case': {'position': {
        'sha256': common.array_digest(position), 'shape': [2], 'dtype': 'float64'}}}}
    monkeypatch.setattr(common, 'read_reference', lambda name: expected)
    (tmp_path / 'summary.json').write_text(json.dumps({'episodes': [], 'tables': []}))
    np.savez(tmp_path / 'case.npz', position=position, qp_ms=np.array([2., 3.]))
    assert common.compare_evaluation('baseline', tmp_path)['passed']
    np.savez(tmp_path / 'case.npz', position=position, qp_ms=np.array([200., 300.]))
    assert common.compare_evaluation('baseline', tmp_path)['passed']
    position[1] += 1e-15
    np.savez(tmp_path / 'case.npz', position=position, qp_ms=np.array([200., 300.]))
    result = common.compare_evaluation('baseline', tmp_path)
    assert not result['passed']
    assert result['differences'] == ['case/position: array differs']


def test_corrupt_reference_is_rejected_before_reading_measurements(tmp_path, monkeypatch):
    monkeypatch.setattr(common, 'REFERENCE', tmp_path)
    (tmp_path / 'catalog.json').write_text(json.dumps({'files': {
        'data/reference/baseline.json.gz': {'sha256': '0' * 64}}}))
    (tmp_path / 'baseline.json.gz').write_bytes(b'changed')
    with pytest.raises(ValueError, match='checksum'):
        common.read_reference('baseline')


def test_binary_scientific_inputs_are_verified_before_reproduction(tmp_path, monkeypatch):
    import hashlib
    reference = tmp_path / 'data/reference'
    reference.mkdir(parents=True)
    payload = reference / 'measurement.npz'
    payload.write_bytes(b'recorded measurement')
    (reference / 'catalog.json').write_text(json.dumps({'files': {
        'data/reference/measurement.npz': {'sha256': hashlib.sha256(payload.read_bytes()).hexdigest()}}}))
    monkeypatch.setattr(common, 'REPO_ROOT', tmp_path)
    monkeypatch.setattr(common, 'REFERENCE', reference)
    assert common.verify_inputs() == 1
    payload.write_bytes(b'changed measurement')
    with pytest.raises(ValueError, match='scientific input checksum'):
        common.verify_inputs()
