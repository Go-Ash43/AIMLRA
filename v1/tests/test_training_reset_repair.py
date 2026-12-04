"""The recorded failing episode is rejected geometrically without redrawing physics."""

import copy
import json

import pytest

from env.core import EdgeSlideCore
from env.episodes import EpisodeSampler, load_episode_config
from training.feasible_reset import ResetFeasibleSampler
from training.runtime import check_runtime_resume, runtime_contract

FAILING_EPISODE_SEED = 191309139


@pytest.mark.parametrize('episode_seed',[FAILING_EPISODE_SEED,4235415884])
def test_exact_failed_training_reset_is_rejected_before_runtime(tmp_path,episode_seed):
    legacy = EpisodeSampler().make_episode(episode_seed, 'train')
    core = EdgeSlideCore()
    with pytest.raises(ValueError, match='no cabinet-feasible reset configuration'):
        core.reset(episode=legacy)
    log = tmp_path/'rejections.jsonl'
    sampler = ResetFeasibleSampler(rejection_path=log)
    repaired = sampler.make_episode(episode_seed, 'train')
    for field in ('seed','mu','mass','com_offset','perception_seed','controller_seed'):
        assert repaired[field] == legacy[field]
    assert repaired['reachability']['attempts']>legacy['reachability']['attempts']
    assert repaired['reachability']['runtime_reset_valid']
    rejected = [json.loads(line) for line in log.read_text().splitlines()]
    assert rejected[0]['slab_start_pose']==legacy['slab_start_pose']
    assert rejected[0]['episode_seed']==episode_seed
    assert not {'mu','mass','com_offset'}.intersection(rejected[0])
    core.reset(episode=repaired)
    assert core.reset_audit['min_sphere_clearance']>=.02-1e-7


def test_repaired_geometry_selection_is_independent_of_physics_distribution():
    original = ResetFeasibleSampler().make_episode(FAILING_EPISODE_SEED, 'train')
    design = copy.deepcopy(load_episode_config())
    design['splits']['train']['mu']=[.1,.2]
    design['mass']=[.4,.5]
    changed = ResetFeasibleSampler(design=design).make_episode(FAILING_EPISODE_SEED, 'train')
    assert changed['mu']!=original['mu'] and changed['mass']!=original['mass']
    assert changed['slab_start_pose']==original['slab_start_pose']
    assert changed['cabinet_height']==original['cabinet_height']
    assert changed['reachability']==original['reachability']


def test_already_feasible_episode_keeps_original_geometry():
    legacy = EpisodeSampler().make_episode(12001,'train')
    repaired = ResetFeasibleSampler().make_episode(12001,'train')
    assert legacy['slab_start_pose']==repaired['slab_start_pose']
    assert legacy['cabinet_height']==repaired['cabinet_height']
    assert legacy['reachability']['attempts']==repaired['reachability']['attempts']


def test_legacy_checkpoint_runtime_upgrade_requires_explicit_acknowledgement(tmp_path):
    _, contract = runtime_contract()
    checkpoint = tmp_path/'checkpoint.zip'
    (tmp_path/'protocol.json').write_text('{}')
    with pytest.raises(ValueError,match='--accept-reset-repair'):
        check_runtime_resume(checkpoint,contract)
    assert check_runtime_resume(checkpoint,contract,accepted=True)
    (tmp_path/'protocol.json').write_text(json.dumps({'training_runtime':contract}))
    assert not check_runtime_resume(checkpoint,contract)
    changed = copy.deepcopy(contract)
    changed['source_hashes']['training/feasible_reset.py']='changed'
    with pytest.raises(ValueError,match='--accept-reset-repair'):
        check_runtime_resume(checkpoint,changed)
