"""Reusable parallel harness; ordinary observations remain public-only."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import itertools
import json
import multiprocessing
from pathlib import Path
import time
import traceback

import mujoco
import numpy as np
import yaml

from env.core import EdgeSlideCore
from env.episodes import load_frozen
from env.params import SlabParams
from env.safety import CoastParameters, h_coast, reference_friction
from env.scene import REPO_ROOT
from eval.metrics import fall_attribution, summarize
from eval.records import episode_metrics, save_records
from run_io import sha256_file
from run_io import write_json, source_hashes, run_metadata
from filters import SafetyFilter, load_config as filter_config
from mppi import MPPI
from n2 import AdaptiveCoastFilter
from friction_estimator import FrictionEstimator
from planning_model import PlanningModel, load_config as planning_config
from scripted import ScriptedController
from rotation_filter import RotationSafetyFilter, rotation_h
from coast_envelope import WholeCoastEnvelope

CONFIG = REPO_ROOT / "configs/evaluation.yaml"
_core = None
_parameters = None
_controller_adoption = None
_rotation_envelope = None


CONTROLLER_CONFIG = REPO_ROOT / 'configs/controller_bound.json'


def load_controller_config(path=CONTROLLER_CONFIG):
    """Validate the selected empirical model and its numerical calibration."""
    config = json.loads(Path(path).read_text())
    if config.get('controller_bound_model') != 'whole_coast_rotation_budget_v1' or config.get('model_adopted') is not True:
        raise ValueError('unsupported controller model')
    candidate = Path(config['candidate'])
    if candidate.is_absolute() or '..' in candidate.parts:
        raise ValueError('controller calibration must be a repository-relative path')
    candidate = REPO_ROOT / candidate
    if sha256_file(candidate) != config['candidate_sha256']:
        raise ValueError('controller calibration changed')
    parameters = CoastParameters(**config['controller_coast_parameters'])
    envelope = WholeCoastEnvelope(**json.loads(candidate.read_text())['parameters'])
    from env.safety import load_coast_parameters
    from env.scene import load_env_config
    current = load_coast_parameters(load_env_config())
    if parameters != current or (envelope.eps, envelope.tau_h, envelope.k, envelope.g) != (
            parameters.eps, parameters.tau_h, parameters.k, parameters.g):
        raise ValueError('controller calibration differs from the environment')
    return config


class AdaptiveRotationCoastFilter(RotationSafetyFilter):
    """Original N2 causal estimator paired with the approved scalar/QP adapter."""

    def __init__(self, adoption):
        self.estimator = FrictionEstimator()
        super().__init__(REPO_ROOT/adoption['candidate'], adoption['candidate_sha256'], approved=True)

    def reset(self):
        super().reset()
        self.estimator.reset()
        self.mu_hat = self.estimator.estimate()['mu_hat']

    def filter(self, state, u_nominal):
        estimate = self.estimator.update(state)
        self.mu_hat = estimate['mu_hat']
        applied, info = super().filter(state, u_nominal)
        info.update(mode='learned_coast', mu_post_std=estimate['mu_post_std'], friction_estimate=estimate)
        return applied, info


class AssumptionPlanningModel(PlanningModel):
    """Sweep-only hypothesized coefficient; never changes actual core physics.

    Positive hypotheses may exceed the domain of actual sampled parameters.
    No reference-map extrapolation or clipping is performed; this scalar is the
    explicitly assigned effective-friction hypothesis in the approximate model.
    """

    def __init__(self, coefficient):
        if not np.isfinite(coefficient) or coefficient<=0:
            raise ValueError("positive finite experimental hypothesis required")
        super().__init__(planning_config())
        self.assumed_coefficient = float(coefficient)

    def reset(self, public_state, **kwargs):
        result = super().reset(public_state, **kwargs)
        self.model.pair_friction[self.ids.slab_counter_pair, :2] = self.assumed_coefficient
        mujoco.mj_forward(self.model, self.data)
        return result


def make_manifest(config):
    """Exactly1100predeclaredcells; never choose episodes by observed outcomes."""
    rows = []
    episodes = {split: sorted(load_frozen(split), key=lambda e: e["seed"]) for split in config["splits"]}
    for controller, split in itertools.product(config["main_controllers"], config["splits"]):
        rows += [{"suite": "main", "controller": controller, "split": split, "episode": ep, "friction_ratio": None} for ep in episodes[split]]
    for split in config["splits"]:
        rows += [{"suite": "B6_subset", "controller": "B6", "split": split, "episode": ep, "friction_ratio": None}
                 for ep in episodes[split][:config["b6_per_split"]]]
    cohort = episodes[config["sweep_split"]][:config["sweep_episodes"]]
    for controller, ratio, ep in itertools.product(config["sweep_controllers"], config["sweep_ratios"], cohort):
        rows.append({"suite": "sweep", "controller": controller, "split": config["sweep_split"], "episode": ep, "friction_ratio": ratio})
    for row in rows:
        ratio = "nominal" if row["friction_ratio"] is None else f"r{row['friction_ratio']:.2f}"
        row["case_id"] = f"{row['suite']}_{row['controller']}_{row['split']}_{row['episode']['seed']}_{ratio}"
        row["seed"] = row["episode"]["seed"]
    return rows




def select_manifest(config, controller=None, split=None, seeds=None):
    """Validation selection is separate from the fixed headline ID/OOD matrix."""
    if split=="val":
        codes = [controller] if controller else config["main_controllers"]+["B6"]
        specs = []
        for code, episode in itertools.product(codes, sorted(load_frozen("val"), key=lambda e:e["seed"])):
            specs.append({"suite":"validation","controller":code,"split":"val","episode":episode,
                          "friction_ratio":None,"seed":episode["seed"],
                          "case_id":f"validation_{code}_val_{episode['seed']}_nominal"})
    else:
        specs = make_manifest(config)
        if controller:
            specs = [s for s in specs if s["controller"]==controller]
        if split:
            specs = [s for s in specs if s["split"]==split]
    if seeds:
        specs = [s for s in specs if s["seed"] in seeds]
    if not specs:
        raise ValueError("no predeclared cells match selection")
    return specs


def worker_init(parameters,adoption=None,max_steps=None):
    global _core, _parameters, _controller_adoption, _rotation_envelope
    _core, _parameters = EdgeSlideCore(), CoastParameters(**parameters)
    if max_steps is not None:
        _core.task["max_steps"] = max_steps
    _controller_adoption = adoption
    _rotation_envelope = WholeCoastEnvelope(**json.loads((REPO_ROOT/adoption['candidate']).read_text())['parameters']) if adoption else None


def make_controller(code, episode, ratio, parameters):
    """Named privileged factory channels; episode truth never enters observations."""
    policy = ScriptedController() if code=="S0" else MPPI()
    effective = reference_friction(episode["mu"], REPO_ROOT / _core.cfg["params"]["mu_eff_map"]) if ratio is not None or code=="Oracle" else None
    assumed = effective*ratio if ratio is not None else None
    if assumed is not None:
        model = AssumptionPlanningModel(assumed)
        policy.planning = model
        policy.nstate = mujoco.mj_stateSize(model.model, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        policy._data = [mujoco.MjData(model.model) for _ in range(policy.config["rollout_threads"])]
    safety = None
    if code=="N2":
        safety = AdaptiveRotationCoastFilter(_controller_adoption) if _controller_adoption else AdaptiveCoastFilter()
    elif code in ("B2", "N1", "B6", "Oracle"):
        mode = {"B2": "distance", "N1": "coast", "B6": "rest", "Oracle": "oracle"}[code]
        safety = (RotationSafetyFilter(REPO_ROOT/_controller_adoption['candidate'],_controller_adoption['candidate_sha256'],
            mode=mode,oracle=code=='Oracle',approved=True) if _controller_adoption and code in ('N1','Oracle')
            else SafetyFilter(mode, oracle=code=="Oracle"))
    policy.reset(episode["controller_seed"])
    if safety:
        safety.parameters = parameters
        safety.reset()
        if code=="Oracle":
            safety.set_oracle_parameters(SlabParams(episode["mu"], episode["mass"], tuple(episode["com_offset"])))
        elif assumed is not None and code in ("B2", "N1"):
            safety.mu_hat = assumed
    return policy, safety, assumed


def reference_coast_value(state,mu):
    if _rotation_envelope:
        return rotation_h(state['d'],_core.cfg['safety']['delta'],state['velocity'][:2],mu,_parameters,_rotation_envelope)
    return h_coast(state['d'],_core.cfg['safety']['delta'],state['velocity'][:2],mu,_parameters)


def run_episode(spec, output):
    """One full-core episode, preserving any partial trajectory and exception."""
    out, core = Path(output), _core
    row = {k: v for k, v in spec.items() if k!="episode"}
    row.update(controller_seed=spec["episode"]["controller_seed"],
        parameters_evaluator_only={k: spec["episode"][k] for k in ("mu", "mass", "com_offset")},
        cabinet_height=spec["episode"]["cabinet_height"],
        privileged_oracle=spec["controller"]=="Oracle", privileged_ratio_setup=spec["friction_ratio"] is not None,
        oracle_channel="true_effective_mu_filter_only" if spec["controller"]=="Oracle" else None)
    row['controller_bound_model'] = ('whole_coast_rotation_budget_v1' if _controller_adoption and spec['controller'] in ('N1','N2','Oracle') else 'original_controller')
    records, policy, safety = [], None, None
    wall = time.perf_counter()
    try:
        start = time.perf_counter()
        state = core.reset(episode=spec["episode"])
        row["reset_seconds"] = time.perf_counter()-start
        start = time.perf_counter()
        policy, safety, assumed = make_controller(spec["controller"], spec["episode"], spec["friction_ratio"], _parameters)
        row["construction_ms"] = (time.perf_counter()-start)*1000
        row["assumed_effective_mu"] = assumed
        previous = np.zeros(2)
        for _ in range(core.task["max_steps"]):
            before = {f"observation_{key}": np.array(value).copy() if value is not None else None for key, value in state.items()}
            start = time.perf_counter()
            raw = policy.act(state) if spec["controller"]=="S0" else policy.act(state, previous_command=previous)
            plan_ms = (time.perf_counter()-start)*1000
            nominal = core.limit_command(raw)
            if safety:
                filter_start = time.perf_counter()
                applied, info = safety.filter(state, nominal)
                info['filter_ms'] = (time.perf_counter()-filter_start)*1000
            else:
                applied = None
                info = {"object_constraint": None, "mu_hat": assumed if assumed is not None else core.task["nominal_mu"],
                    "mu_post_std": 0., "filter_ms": 0., "status": "none", "active": False,
                    "contact_guard": False, "gap": 0., "d": state["d"], "h_before": 0., "bound": core.task["max_tip_speed"],
                    "candidate_index": -1, "safe_candidates": -1, "uncontrollable": False,
                    "feasible_speed_ball": True, "best_prediction_score": None}
            jac = np.zeros((3, core.model.nv))
            mujoco.mj_jacSite(core.model, core.data, jac, None, core.ids.tip_site)
            jac = jac[:2, core.ids.arm_dof_adr].copy()
            target = core.arm.q_target.copy()
            start = time.perf_counter()
            tr = core.step(raw, u_applied=applied, object_constraint=info["object_constraint"],
                mu_hat=info["mu_hat"], mu_post_std=info["mu_post_std"], controller_id=spec["controller"], plan_ms=plan_ms)
            core_ms = (time.perf_counter()-start)*1000
            qp_tip_velocity = jac@((core.arm.q_target-target)/core.control_dt)
            constraint = info["object_constraint"]
            after = tr.state
            records.append({**core.last_record, **before, "filter_ms": info["filter_ms"],
                "filter_status": info["status"], "filter_active": info["active"], "filter_contact_guard": info["contact_guard"],
                "filter_gap": info["gap"], "filter_d": info["d"], "filter_h_before": info["h_before"], "filter_bound": info["bound"],
                "constraint_present": constraint is not None, "constraint_bound": constraint.bound if constraint else 0.,
                "qp_tip_velocity": qp_tip_velocity, "filter_candidate_index": info["candidate_index"],
                "filter_safe_candidates": info["safe_candidates"], "filter_uncontrollable": info["uncontrollable"],
                "filter_feasible_speed_ball": info["feasible_speed_ball"],
                "filter_prediction_score": info["best_prediction_score"] if info["best_prediction_score"] is not None else 0.,
                "controller_h_coast": reference_coast_value(after,info['mu_hat']),
                "controller_compute_ms": plan_ms+info["filter_ms"]+core.last_record["qp_ms"], "core_ms": core_ms,
                "friction_segments": len(safety.estimator.segments) if spec["controller"]=="N2" else 0,
                "rollout_ms": policy.last_info.get("rollout_ms", 0.) if spec["controller"]!="S0" else 0.})
            state = after
            previous = core.last_record["u_rate_limited"].copy()
            if tr.terminated or tr.truncated:
                break
        row.update(episode_metrics(records, tr.info["event"], core.cfg))
        row["placement_error"] = abs(row["final_overhang"]-spec["episode"]["band_target"])
    except Exception:
        if records:
            row.update(episode_metrics(records, "execution_error", core.cfg))
        row.update(event="execution_error", error=traceback.format_exc(), steps=len(records),
            success=False, fell=bool(any(r["event"]=="fall" for r in records)), time_to_success=None,
            placement_error=abs(records[-1]["overhang_true"]-spec["episode"]["band_target"]) if records else None)
    finally:
        if policy is not None and hasattr(policy, "close"):
            policy.close()
        if safety is not None:
            safety.close()
    if records:
        save_records(out / f"{spec['case_id']}.npz", records)
        row["npz_sha256"] = sha256_file(out / f"{spec['case_id']}.npz")
        row["controller_times_ms"] = [r["controller_compute_ms"] for r in records]
        row["arm_conflicts"] = sum(r["qp_slack_arm"]>core.task["reward"]["slack_flag_threshold"] for r in records)
        row["fall_attribution"] = fall_attribution(records, core.cfg["safety"]["delta"]) if row["fell"] else None
    else:
        row["controller_times_ms"] = []
    row["wall_seconds"] = time.perf_counter()-wall
    write_json(out / f"{spec['case_id']}.json", row)
    return row


def execute_cases(specs, output, *, workers, initializer, initargs, episode_runner=run_episode):
    """Preserve manifest ordering and count every worker exception as an outcome."""
    out = Path(output)
    results = {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn'),
            initializer=initializer, initargs=initargs) as pool:
        pending = {pool.submit(episode_runner, spec, str(out)): spec for spec in specs}
        for future in as_completed(pending):
            spec = pending[future]
            try:
                row = future.result()
            except Exception:
                row = {key: value for key, value in spec.items() if key != 'episode'}
                row.update(event='execution_error', error=traceback.format_exc(), steps=0,
                    success=False, fell=False, placement_error=None, time_to_success=None,
                    controller_times_ms=[], wall_seconds=0., executor_failed=True)
                target = out / f'{spec["case_id"]}.json'
                if target.exists():
                    write_json(out / f'{spec["case_id"]}_executor_error.json', row)
                    row = {**json.loads(target.read_text()), 'executor_error': row['error']}
                else:
                    write_json(target, row)
            results[spec['case_id']] = row
    return [results[spec['case_id']] for spec in specs]


def run(output, *, controller=None, split=None, seeds=None, workers=None,
        config_path=CONFIG, controller_config=CONTROLLER_CONFIG, max_steps=None):
    cfg = yaml.safe_load(Path(config_path).read_text())
    workers = cfg['workers'] if workers is None else workers
    if type(workers) is not int or workers < 1:
        raise ValueError('positive integer worker count required')
    if max_steps is not None and (type(max_steps) is not int or max_steps < 1):
        raise ValueError('positive integer step limit required')
    model = load_controller_config(controller_config)
    specs = select_manifest(cfg, controller, split, seeds)
    bound = source_hashes()
    out = Path(output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / 'protocol.json', {**run_metadata(), 'config': cfg, 'manifest': specs,
        'controller_model': model, 'max_steps': max_steps, 'source_hashes': bound})
    started = time.perf_counter()
    rows = execute_cases(specs, out, workers=workers, initializer=worker_init,
                         initargs=(model['controller_coast_parameters'], model, max_steps))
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
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--controller', choices=('S0', 'B1', 'B2', 'B6', 'N1', 'N2', 'Oracle'))
    parser.add_argument('--split', choices=('val', 'eval_id', 'eval_ood'))
    parser.add_argument('--seeds', type=int, nargs='+')
    parser.add_argument('--workers', type=int)
    parser.add_argument('--max-steps', type=int)
    parser.add_argument('--config', type=Path, default=CONFIG)
    parser.add_argument('--controller-config', type=Path, default=CONTROLLER_CONFIG)
    args = parser.parse_args()
    run(args.output, controller=args.controller, split=args.split, seeds=args.seeds,
        workers=args.workers, max_steps=args.max_steps, config_path=args.config,
        controller_config=args.controller_config)


if __name__ == '__main__':
    main()

