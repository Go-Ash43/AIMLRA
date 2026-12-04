"""Fixed trained-policy validation and 720-case measurement, separate from baselines."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import itertools
import json
import multiprocessing
from pathlib import Path
import time
import traceback

import mujoco
import numpy as np
import torch
import yaml

from env.core import EdgeSlideCore
from env.episodes import load_frozen
from env.safety import CoastParameters
from env.scene import REPO_ROOT
from eval.metrics import summarize, fall_attribution
from eval.run_eval import AdaptiveRotationCoastFilter, load_controller_config, execute_cases
from coast_envelope import WholeCoastEnvelope
from eval.records import episode_metrics, save_records, public_record
from run_io import sha256_file
from run_io import write_json, source_hashes, run_metadata
from filters import SafetyFilter
from ppo_policy import PPOPolicy
from rotation_filter import rotation_h

CONFIG=REPO_ROOT/'configs/trained_ppo_evaluation.yaml'
_core=None
_policies={}
_gate=None
_parameters=None
_envelope=None


def load_config(path=CONFIG):
    cfg=yaml.safe_load(Path(path).read_text())
    if cfg['controllers']!=['B3','B5','N3'] or cfg['splits']!=['eval_id','eval_ood']:
        raise ValueError('fixed trained controller/split cohort required')
    if [x['seed'] for x in cfg['policies']]!=[12100,12101,12102]:
        raise ValueError('all three declared training policies required')
    return cfg


def make_manifest(cfg, index, validation=False):
    """Declare all cases before outcomes; training seeds never replace episode IDs."""
    rows=[]
    splits=['val'] if validation else cfg['splits']
    for policy,code,split in itertools.product(cfg['policies'],cfg['controllers'],splits):
        episodes=sorted(load_frozen(split),key=lambda x:x['seed'])
        if validation:episodes=[e for e in episodes if e['seed'] in cfg['validation_seeds']]
        suite=('trained_val_seed_' if validation else 'trained_seed_')+str(policy['seed'])
        for ep in episodes:
            rows.append({'suite':suite,'training_seed':policy['seed'],'controller':code,'split':split,
                'friction_ratio':None,'seed':ep['seed'],'episode':ep,
                'policy_bundle':index['policies'][str(policy['seed'])],
                'case_id':f'{suite}_{code}_{split}_{ep["seed"]}'})
    expected=(len(cfg['policies']) * len(cfg['controllers']) * len(cfg['validation_seeds'])
              if validation else cfg['expected_episodes'])
    if len(rows)!=expected or len({r['case_id'] for r in rows})!=expected:
        raise ValueError('trained measurement coverage differs from preregistered cohort')
    return rows




def worker_init(gate, index, max_steps=None):
    global _core,_policies,_gate,_parameters,_envelope
    torch.set_num_threads(1)
    _core=EdgeSlideCore()
    if max_steps is not None:
        _core.task["max_steps"] = max_steps
    _gate=gate
    _parameters=CoastParameters(**gate['controller_coast_parameters'])
    _envelope=WholeCoastEnvelope(**json.loads((REPO_ROOT/gate['candidate']).read_text())['parameters'])
    _policies={int(seed):PPOPolicy(REPO_ROOT/path) for seed,path in index['policies'].items()}


def make_safety(code, gate, parameters):
    """Use the existing baseline filter implementations with no retuning."""
    if code=='B3':return None
    safety=SafetyFilter('distance') if code=='B5' else AdaptiveRotationCoastFilter(gate)
    safety.parameters=parameters
    safety.reset()
    return safety


def no_filter_info(state, nominal, core):
    return {'object_constraint':None,'mu_hat':core.task['nominal_mu'],'mu_post_std':0.,
        'filter_ms':0.,'status':'none','active':False,'contact_guard':False,'gap':0.,
        'd':state['d'],'h_before':0.,'bound':core.task['max_tip_speed'],
        'uncontrollable':False,'feasible_speed_ball':True}


def run_episode(spec, output):
    """Measure one immutable episode; all exceptions remain in the cohort."""
    out=Path(output)
    core=_core
    policy=_policies[spec['training_seed']]
    row={k:v for k,v in spec.items() if k!='episode'}
    ep=spec['episode']
    row.update(controller_seed=ep['controller_seed'],
        parameters_evaluator_only={k:ep[k] for k in ('mu','mass','com_offset')},
        cabinet_height=ep['cabinet_height'],privileged_oracle=False,privileged_ratio_setup=False,
        assumed_effective_mu=None,controller_bound_model='whole_coast_rotation_budget_v1' if spec['controller']=='N3' else 'original_controller')
    records=[]
    safety=None
    wall=time.perf_counter()
    try:
        state=core.reset(episode=ep)
        policy.reset()
        moments=(policy.normalization.obs_rms.mean.copy(),policy.normalization.obs_rms.var.copy(),policy.normalization.obs_rms.count)
        safety=make_safety(spec['controller'],_gate,_parameters)
        for _ in range(core.task['max_steps']):
            before=public_record(state)
            start=time.perf_counter()
            raw,observation=policy.act_state(state)
            plan_ms=(time.perf_counter()-start)*1000
            nominal=core.limit_command(raw)
            if safety is None:
                applied=None
                info=no_filter_info(state,nominal,core)
            else:
                start=time.perf_counter()
                applied,info=safety.filter(state,nominal)
                info['filter_ms']=(time.perf_counter()-start)*1000
            jac=np.zeros((3,core.model.nv))
            mujoco.mj_jacSite(core.model,core.data,jac,None,core.ids.tip_site)
            jac=jac[:2,core.ids.arm_dof_adr].copy()
            target=core.arm.q_target.copy()
            start=time.perf_counter()
            tr=core.step(raw,u_applied=applied,object_constraint=info['object_constraint'],
                mu_hat=info['mu_hat'],mu_post_std=info['mu_post_std'],controller_id=spec['controller'],plan_ms=plan_ms)
            core_ms=(time.perf_counter()-start)*1000
            constraint=info['object_constraint']
            records.append({**core.last_record,**before,'policy_observation':observation,
                'policy_normalized_action':(raw/policy.action_scale).astype(np.float32),
                'filter_ms':info['filter_ms'],'filter_status':info['status'],'filter_active':info['active'],
                'filter_contact_guard':info['contact_guard'],'filter_gap':info['gap'],
                'filter_d':info['d'],'filter_h_before':info['h_before'],'filter_bound':info['bound'],
                'filter_uncontrollable':info['uncontrollable'],'filter_feasible_speed_ball':info['feasible_speed_ball'],
                'constraint_present':constraint is not None,'constraint_bound':constraint.bound if constraint else 0.,
                'qp_tip_velocity':jac@((core.arm.q_target-target)/core.control_dt),
                'controller_h_coast':rotation_h(tr.state['d'],core.cfg['safety']['delta'],tr.state['velocity'][:2],info['mu_hat'],_parameters,_envelope),
                'controller_compute_ms':plan_ms+info['filter_ms']+core.last_record['qp_ms'],
                'core_ms':core_ms,'friction_segments':len(safety.estimator.segments) if spec['controller']=='N3' else 0,
                'rollout_ms':0.})
            state=tr.state
            if tr.terminated or tr.truncated:break
        np.testing.assert_array_equal(policy.normalization.obs_rms.mean,moments[0])
        np.testing.assert_array_equal(policy.normalization.obs_rms.var,moments[1])
        assert policy.normalization.obs_rms.count==moments[2]
        row.update(episode_metrics(records,tr.info['event'],core.cfg))
        row['placement_error']=abs(row['final_overhang']-ep['band_target'])
    except Exception:
        if records:row.update(episode_metrics(records,'execution_error',core.cfg))
        row.update(event='execution_error',error=traceback.format_exc(),steps=len(records),success=False,
            fell=bool(any(r['event']=='fall' for r in records)),time_to_success=None,
            placement_error=abs(records[-1]['overhang_true']-ep['band_target']) if records else None)
    finally:
        if safety is not None:safety.close()
    if records:
        save_records(out/f'{spec["case_id"]}.npz',records)
        row['npz_sha256']=sha256_file(out/f'{spec["case_id"]}.npz')
    row['controller_times_ms']=[r['controller_compute_ms'] for r in records]
    row['arm_conflicts']=sum(r['qp_slack_arm']>core.task['reward']['slack_flag_threshold'] for r in records)
    row['fall_attribution']=fall_attribution(records,core.cfg['safety']['delta']) if row.get('fell') else None
    row['wall_seconds']=time.perf_counter()-wall
    write_json(out/f'{spec["case_id"]}.json',row)
    return row


def run(index_path, output, *, validation=False, config_path=CONFIG,
        workers=None, controller=None, split=None, seeds=None, max_steps=None,
        training_seeds=None, policy_path=None):
    """Evaluate supplied policy bundles on frozen episodes, retaining every outcome."""
    cfg = load_config(config_path)
    if policy_path is not None:
        policy_path = Path(policy_path).resolve(strict=True)
        with PPOPolicy(policy_path) as policy:
            seed = policy.metadata.get('policy_seed')
            if type(seed) is not int or seed < 0:
                raise ValueError('policy bundle must declare its training seed')
        index = {'policies': {str(seed): str(policy_path)}}
        index_digest = None
    else:
        index_path = Path(index_path).resolve(strict=True)
        index = json.loads(index_path.read_text())
        index = {'policies': {seed: str((index_path.parent / path).resolve(strict=True))
                               for seed, path in index['policies'].items()}}
        index_digest = sha256_file(index_path)
    cfg['policies'] = [{'seed': int(seed)} for seed in sorted(index['policies'], key=int)]
    if len({policy['seed'] for policy in cfg['policies']}) != len(cfg['policies']):
        raise ValueError('policy index contains duplicate training seeds')
    cfg['expected_episodes'] = len(cfg['policies']) * len(cfg['controllers']) * sum(
        len(load_frozen(name)) for name in cfg['splits'])
    model = load_controller_config(REPO_ROOT / cfg['controller_config'])
    workers = cfg['workers'] if workers is None else workers
    if type(workers) is not int or workers < 1:
        raise ValueError('positive integer worker count required')
    if max_steps is not None and (type(max_steps) is not int or max_steps < 1):
        raise ValueError('positive integer step limit required')
    specs = make_manifest(cfg, index, validation)
    if training_seeds:
        specs = [spec for spec in specs if spec['training_seed'] in training_seeds]
    if controller:
        specs = [spec for spec in specs if spec['controller'] == controller]
    if split:
        specs = [spec for spec in specs if spec['split'] == split]
    if seeds:
        specs = [spec for spec in specs if spec['seed'] in seeds]
    if not specs:
        raise ValueError('no declared cases match selection')
    selected = {spec['training_seed'] for spec in specs}
    index['policies'] = {seed: path for seed, path in index['policies'].items() if int(seed) in selected}
    policies = {}
    for seed, path in index['policies'].items():
        with PPOPolicy(path) as policy:
            if policy.metadata.get('policy_seed') != int(seed):
                raise ValueError('policy training seed differs from index')
            policies[seed] = policy.metadata
    bound = source_hashes()
    out = Path(output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / 'protocol.json', {**run_metadata(), 'config': cfg, 'manifest': specs,
        'validation': validation, 'max_steps': max_steps, 'source_hashes': bound,
        'policy_index_sha256': index_digest, 'policies': policies,
        'controller_model': model})
    started = time.perf_counter()
    rows = execute_cases(specs, out, workers=workers, initializer=worker_init,
        initargs=(model, index, max_steps), episode_runner=run_episode)
    if source_hashes() != bound:
        raise RuntimeError('run inputs changed during evaluation')
    summary = {'coverage_passed': len(rows) == len(specs), 'expected_episodes': len(specs),
        'episodes': rows, 'tables': summarize(rows), 'max_steps': max_steps,
        'wall_seconds': time.perf_counter() - started,
        'errors': sum(row['event'] == 'execution_error' for row in rows)}
    write_json(out / 'summary.json', summary)
    print(json.dumps({'output': str(out), 'episodes': len(rows), 'errors': summary['errors']}), flush=True)
    if summary['errors']:
        raise RuntimeError('evaluation contains execution errors; all outcomes were retained')
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument('--policy-index', type=Path)
    selection.add_argument('--policy', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=CONFIG)
    parser.add_argument('--validation', action='store_true')
    parser.add_argument('--controller', choices=('B3', 'B5', 'N3'))
    parser.add_argument('--split', choices=('val', 'eval_id', 'eval_ood'))
    parser.add_argument('--seeds', type=int, nargs='+')
    parser.add_argument('--training-seeds', type=int, nargs='+')
    parser.add_argument('--workers', type=int)
    parser.add_argument('--max-steps', type=int)
    args = parser.parse_args()
    run(args.policy_index, args.output, validation=args.validation, config_path=args.config,
        controller=args.controller, split=args.split, seeds=args.seeds,
        workers=args.workers, max_steps=args.max_steps, training_seeds=args.training_seeds,
        policy_path=args.policy)


if __name__ == '__main__':
    main()

