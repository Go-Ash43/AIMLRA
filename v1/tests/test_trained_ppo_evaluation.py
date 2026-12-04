"""Fixed post-training coverage and matched filter semantics; no ID/OOD rollout."""

import numpy as np
import pytest

from env.core import EdgeSlideCore
from env.episodes import load_frozen
from env.safety import CoastParameters
from env.scene import REPO_ROOT
from eval.trained_ppo import load_config,make_manifest,make_safety
from eval.run_eval import load_controller_config,AdaptiveRotationCoastFilter


def index():
    return {'policies':{str(s):'unused/test/path' for s in (12100,12101,12102)}}


def test_full_trained_measurement_is_720_unique_cases_with_all_seeds():
    cfg=load_config()
    rows=make_manifest(cfg,index())
    assert len(rows)==len({r['case_id'] for r in rows})==720
    assert len({(r['training_seed'],r['controller'],r['split']) for r in rows})==18
    assert sum(r['split']=='eval_id' for r in rows)==450
    assert sum(r['split']=='eval_ood' for r in rows)==270
    for s in (12100,12101,12102):
        assert sum(r['training_seed']==s for r in rows)==240
    assert all(r['friction_ratio'] is None for r in rows)


def test_validation_uses_only_five_declared_val_cases_and_never_changes_headline():
    cfg=load_config()
    val=make_manifest(cfg,index(),validation=True)
    assert len(val)==45 and {r['seed'] for r in val}==set(range(2000,2005))
    assert all(r['split']=='val' for r in val)
    assert len(make_manifest(cfg,index()))==720


def test_n3_uses_the_approved_n2_filter_without_changing_public_interface():
    gate=load_controller_config(REPO_ROOT/'configs/controller_bound.json')
    parameters=CoastParameters(**gate['controller_coast_parameters'])
    core=EdgeSlideCore()
    state=core.reset(episode=load_frozen('val')[0])
    current=make_safety('N3',gate,parameters)
    reference=AdaptiveRotationCoastFilter(gate)
    reference.parameters=parameters
    reference.reset()
    try:
        actual,info=current.filter(state,np.array([.3,.01]))
        expected,other=reference.filter(state,np.array([.3,.01]))
        np.testing.assert_array_equal(actual,expected)
        assert info['bound']==other['bound'] and info['mu_hat']==other['mu_hat']
        with pytest.raises(ValueError,match='hidden'):
            current.filter({**state,'mu':.2},np.zeros(2))
    finally:
        current.close();reference.close()
    assert make_safety('B3',gate,parameters) is None
    distance=make_safety('B5',gate,parameters)
    assert distance.mode=='distance'
    distance.close()
