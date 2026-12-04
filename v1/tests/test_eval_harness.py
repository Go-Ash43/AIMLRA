"""Coverage/privacy/accounting tests; no ID/OOD episode rollout or tuning."""

import json

import numpy as np
import pytest
import yaml

from env.episodes import load_frozen
from eval.metrics import group_key, summarize, wilson
from eval.run_eval import CONFIG, AssumptionPlanningModel, load_controller_config, make_manifest, select_manifest


def test_exact_predeclared_evaluation_coverage():
    config = yaml.safe_load(CONFIG.read_text())
    rows = make_manifest(config)
    assert len(rows)==len({r["case_id"] for r in rows})==1100
    assert len({group_key(r) for r in rows})==44
    b6 = [r for r in rows if r["suite"]=="B6_subset"]
    assert [r["seed"] for r in b6 if r["split"]=="eval_id"]==list(range(3000, 3010))
    assert [r["seed"] for r in b6 if r["split"]=="eval_ood"]==list(range(4000, 4010))
    sweep = [r for r in rows if r["suite"]=="sweep"]
    assert {r["seed"] for r in sweep}==set(range(3000, 3020))
    assert len(sweep)==600


def test_validation_selection_does_not_change_headline_cohort():
    config = yaml.safe_load(CONFIG.read_text())
    rows = select_manifest(config,"N2","val",[2000,2001])
    assert len(rows)==2 and all(r['suite']=='validation' for r in rows)
    assert {r['seed'] for r in rows}=={2000,2001}
    assert len(make_manifest(config))==1100
    with pytest.raises(ValueError):
        select_manifest(config,"N2","val",[999999])


def test_exception_keeps_original_rate_denominator():
    common = {"suite": "main", "controller": "B1", "split": "eval_id", "friction_ratio": None}
    rows = [{**common, "event": "success", "steps": 2, "fell": False, "controller_times_ms": [1., 3.], "placement_error": .001, "time_to_success": .08},
            {**common, "event": "execution_error", "steps": 0, "fell": False, "placement_error": None}]
    result = summarize(rows)[0]
    assert result["episodes"]==2 and result["success_rate"]==.5 and result["errors"]==1
    assert result["fall_rate_is_lower_bound"] and result["unknown_outcomes"]==1
    assert result["placement_error_cases"]==1 and result["mean_compute_ms"]==2.
    assert result["timed_controls"]==2


def test_wilson_retains_zero_and_all_event_bounds():
    low, high = wilson(0, 20)
    assert low==0 and 0<high<.2
    low, high = wilson(20, 20)
    assert .8<low<1 and high==1
    with pytest.raises(ValueError):
        wilson(1, 0)


def test_ratio_hypothesis_is_separate_from_public_observations():
    state = {"pose": np.array([.5, 0., 0.]), "velocity": np.zeros(3),
        "tip_pos": np.array([.39, 0., .015]), "tip_vel": np.zeros(3)}
    model = AssumptionPlanningModel(1.2)
    model.reset(state)
    assert model.model.pair_friction[model.ids.slab_counter_pair, 0]==1.2
    assert model.env_config["params"]["limits"]["mu"]==[.05, 1.]
    with pytest.raises(ValueError, match="hidden"):
        model.reset({**state, "mu": .2})
    with pytest.raises(ValueError):
        AssumptionPlanningModel(np.nan)


def test_episode_reset_exception_is_saved(tmp_path, monkeypatch):
    import eval.run_eval as runner
    class BrokenCore:
        def reset(self, **kwargs):
            raise RuntimeError("injected reset failure")
    monkeypatch.setattr(runner, "_core", BrokenCore())
    ep = load_frozen("val")[0]
    spec = {"case_id": "error", "suite": "test", "controller": "B1", "split": "val", "seed": ep["seed"], "episode": ep, "friction_ratio": None}
    row = runner.run_episode(spec, tmp_path)
    assert row["event"]=="execution_error" and row["steps"]==0
    assert "injected reset failure" in row["error"]
    assert json.loads((tmp_path / "error.json").read_text())==row


def test_adopted_factory_preserves_n2_causality_privacy_and_original_core():
    import eval.run_eval as runner
    from env.scene import REPO_ROOT
    from rotation_filter import RotationSafetyFilter
    from env.safety import h_coast
    gate = load_controller_config(REPO_ROOT/'configs/controller_bound.json')
    runner.worker_init(gate['controller_coast_parameters'],gate)
    episode = load_frozen('val')[0]
    state = runner._core.reset(episode=episode)
    assert runner.reference_coast_value(state,.05)<h_coast(state['d'],runner._core.cfg['safety']['delta'],state['velocity'][:2],.05,runner._parameters)
    for code in ('N1','N2','Oracle'):
        policy,safety,_ = runner.make_controller(code,episode,None,runner._parameters)
        try:
            assert isinstance(safety,RotationSafetyFilter)
            assert safety.parameters is runner._parameters
            with pytest.raises(ValueError,match='hidden'):
                safety.filter({**state,'mu':episode['mu']},np.zeros(2))
            safety.reset()
            if code=='N2':
                assert not safety.estimator.segments
                assert safety.mu_hat==safety.estimator.estimate()['mu_hat']==.05
            if code=='Oracle':
                with pytest.raises(ValueError,match='configured'):
                    safety.filter(state,np.zeros(2))
        finally:
            safety.close()
            policy.close()
