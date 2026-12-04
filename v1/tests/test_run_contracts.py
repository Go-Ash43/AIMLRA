"""Portable model binding, checkpoint integrity and failed-worker accounting."""

import json
import shutil

import numpy as np
import pytest
import yaml

from env.scene import REPO_ROOT
from eval.run_eval import execute_cases, load_controller_config
from policy_bundle import create_placeholder, package_pair
from ppo_policy import PPOPolicy
from run_io import environment_hashes, sha256_file, write_json


@pytest.fixture
def policy_pair(tmp_path):
    config = yaml.safe_load((REPO_ROOT / 'configs/policy.yaml').read_text())['placeholder']
    target = tmp_path / 'policy'
    observations = np.random.default_rng(42).normal(size=(4, 25)).astype(np.float32)
    create_placeholder(target, config, observations)
    return target


def test_policy_rejects_a_different_environment_contract(policy_pair):
    path = policy_pair / 'bundle.json'
    meta = json.loads(path.read_text())
    meta['environment_sha256'] = '0' * 64
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match='environment'):
        PPOPolicy(policy_pair)


@pytest.mark.parametrize('field', ['candidate_sha256', 'controller_coast_parameters'])
def test_controller_rejects_changed_calibration(tmp_path, field):
    document = load_controller_config()
    if field == 'candidate_sha256':
        document[field] = '0' * 64
    else:
        document[field]['tau_eff'] += .001
    path = tmp_path / 'controller.json'
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match='calibration'):
        load_controller_config(path)


def test_pair_packaging_rejects_an_uncommitted_normalizer(policy_pair, tmp_path):
    run = tmp_path / 'run'
    run.mkdir()
    shutil.copyfile(policy_pair / 'policy.zip', run / 'final.zip')
    shutil.copyfile(policy_pair / 'vecnormalize.pkl', run / 'final.pkl')
    write_json(run / 'metadata.json', {'environment_hashes': environment_hashes(), 'ppo_config': {'seed': 42}})
    write_json(run / 'checkpoints.json', [{'prefix': 'final', 'timesteps': 0,
        'policy_sha256': sha256_file(run / 'final.zip'), 'normalization_sha256': '0' * 64}])
    out = tmp_path / 'packaged'
    with pytest.raises(ValueError, match='pair differs'):
        package_pair(run / 'final.zip', run / 'final.pkl', out, 0)
    assert not out.exists()


def test_invalid_json_never_creates_a_partial_artifact(tmp_path):
    path = tmp_path / 'summary.json'
    with pytest.raises(ValueError):
        write_json(path, {'metric': float('nan')})
    assert not path.exists()


def broken_initializer():
    raise RuntimeError('intentional worker initialization failure')


def test_executor_initialization_failure_keeps_every_case_and_manifest_order(tmp_path):
    specs = [{'case_id': f'case_{number}'} for number in (3, 1, 2)]
    rows = execute_cases(specs, tmp_path, workers=1, initializer=broken_initializer, initargs=())
    assert [row['case_id'] for row in rows] == ['case_3', 'case_1', 'case_2']
    assert all(row['event'] == 'execution_error' and row['steps'] == 0 for row in rows)
    assert all(json.loads((tmp_path / f'{row["case_id"]}.json').read_text()) == row for row in rows)
