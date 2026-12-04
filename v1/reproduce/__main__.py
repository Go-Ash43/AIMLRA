"""Reproduce final v1 measurements from portable checkpoints and scientific inputs."""

from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import json
import multiprocessing
from pathlib import Path

import mujoco
import numpy as np

from env.scene import REPO_ROOT, load_env_config, reset_to_start
from run_io import sha256_file, source_hashes, run_metadata, write_json
from reproduce.common import REFERENCE, compare_evaluation, compare_releases, differences, read_reference, verify_inputs


def calibration(out):
    results = {}
    for cone in ('pyramidal', 'elliptic'):
        target = out / cone
        target.mkdir()
        results[cone] = calibration_cone(target, cone)
    return {'passed': all(result['passed'] for result in results.values()),
            'launches': sum(result['launches'] for result in results.values()), 'cones': results}


def calibration_cone(out, cone):
    from reproduce.calibration import CalibSetup, load_calibration_config, run_plan, run_launch, summarize
    reference = read_reference('calibration_' + cone)
    cfg, fcfg = reference['scene_config'], reference['calibration_config']
    setup = CalibSetup.build(cfg, fcfg, cone)
    rows, traces = [], {}
    for index, spec in enumerate(run_plan(cfg, fcfg)):
        row = run_launch(setup, spec['mu'], spec['mass'], spec['speed'], spec['deg'], spec['start'])
        trace = row.pop('_trace')
        rows.append(row)
        traces.update({f'run{index:03d}_{key}': value for key, value in trace.items()})
    with np.load(REFERENCE / ('calibration_' + cone + '.npz'), allow_pickle=False) as expected:
        for key, value in traces.items():
            np.testing.assert_array_equal(value, expected[key], err_msg=key)
    result = summarize(rows, cfg, fcfg)
    changed = differences(result, reference['summary'])
    np.savez_compressed(out / 'traces.npz', **traces)
    write_json(out / 'measurements.json', result)
    return {'passed': not changed, 'launches': len(rows), 'differences': changed}


def contact(out):
    from reproduce.contact import AuditCore, endpoint_indices, predict, score
    from env.contacts import step_with_checks
    calibration = json.loads((REPO_ROOT / 'data/calibration/contact_detector_deceleration.json').read_text())
    reference = read_reference('contact')
    design = reference['design']
    core, cases, predictions, force_predictions = AuditCore(), [], [], []
    rule = calibration['geometry_rule']
    with np.load(REFERENCE / 'contact_measurements.npz', allow_pickle=False) as expected, core.capture_forces():
        for seed in design['seeds']:
            core.samples.clear()
            core.force_record = (np.nan, np.nan, np.nan)
            core.reset(seed=seed, split=design['split'])
            targets = []
            for step in range(round(design['duration'] / core.control_dt)):
                time = step * core.control_dt
                speed = (design['push_speed'] if time < design['push_duration'] else
                    -design['retreat_speed'] if time < design['push_duration'] + design['retreat_duration'] else 0.)
                result = core.step(np.array([speed, 0.]))
                if result.terminated or result.truncated:
                    raise RuntimeError('contact validation terminated early')
                targets.append(float(core.data.time))
            step_with_checks(core.model, core.data, core.ids, 1, core.monitor, core._measure, core.scanner)
            case = {key: np.asarray([row[key] for row in core.samples]) for key in core.samples[0]}
            case.update(source_time=np.asarray(targets), seed=seed)
            indices = endpoint_indices(case, design['timestep'], design['endpoints'])
            predictions.append(predict(case['all_evidence'], case['tip'], design['timestep'],
                calibration['innovation_norm_threshold'], rule['acceleration_lower'], rule['acceleration_upper'],
                rule['hold_physics_steps'], rule['acceleration_offset'])[indices])
            force_predictions.append(case['all_evidence'][indices + 1] > calibration['innovation_norm_threshold'])
            for key in ('all_time', 'all_truth', 'all_evidence', 'tip', 'interval_force', 'source_time',
                        'q', 'fingers', 'applied_control', 'estimated_pose'):
                np.testing.assert_array_equal(case[key], expected[f'{seed}_{key}'], err_msg=f'{seed}/{key}')
            np.savez_compressed(out / f'case_{seed}.npz', **case)
            cases.append(case)
    actual = {'geometric': score(cases, predictions, design, 'geometric'),
        'force': score(cases, force_predictions, design, 'force'),
        'sensitivity': [score(cases, force_predictions, design, 'force', threshold)
                        for threshold in design['force_sensitivity_newtons']]}
    changed = differences(actual, {key: reference[key] for key in actual})
    write_json(out / 'measurements.json', actual)
    return {'passed': not changed, 'episodes': len(cases), 'endpoints': len(cases) * design['endpoints'], 'differences': changed}


def arm(out):
    from reproduce.arm import Rig, step_response, push_test, cabinet_drive, validation_predictions
    cfg = load_env_config()
    tests = cfg['controller_checks']
    rig, traces = Rig(cfg), {}
    steps, validation, pushes, cabinets = [], [], [], []
    def retain(prefix, values):
        traces.update({prefix + '_' + key: value for key, value in values.items()})
    for fitting, speeds, target, prefix in [(True, tests['speeds'], steps, 'step'),
                                           (False, tests['validation_speeds'], validation, 'validate')]:
        for speed in speeds:
            row, values = step_response(rig, float(speed), fitting)
            target.append(row); retain(f'{prefix}_{float(speed)}', values)
    for speed, duration in zip(tests['speeds'], tests['push_durations']):
        row, values = push_test(rig, float(speed), float(duration))
        pushes.append(row); retain(f'push_{float(speed)}', values)
    for height in cfg['cabinet']['heights']:
        row, values = cabinet_drive(cfg, float(height))
        cabinets.append(row); retain(f'cabinet_{float(height)}', values)
    lowest, values = push_test(Rig(cfg, min(cfg['cabinet']['heights'])),
                              float(tests['track_speed']), float(tests['push_durations'][1]))
    retain('h5', values)
    predictions = {family: validation_predictions(steps, validation, traces, family)
                   for family in ('first_order', 'gain_dead_time')}
    actual = {'steps': steps, 'validation': validation, 'validation_predictions': predictions,
              'pushes': pushes, 'cabinet_drive': cabinets, 'h5_push_lowest_cabinet': lowest}
    reference = read_reference('arm')
    changed = differences(actual, {key: reference[key] for key in actual})
    with np.load(REFERENCE / 'arm_measurements.npz', allow_pickle=False) as expected:
        for key, value in traces.items():
            np.testing.assert_array_equal(value, expected[key], err_msg=key)
    np.savez_compressed(out / 'traces.npz', **traces)
    write_json(out / 'measurements.json', actual)
    return {'passed': not changed, 'traces': len(traces), 'differences': changed}


def coast(out):
    from reproduce.physics import make_source, fit_envelope, fit_self_check, strict_check
    reference = read_reference('coast')
    with np.load(REFERENCE / 'coast_measurements.npz', allow_pickle=False) as data:
        def source(record):
            prefix = record['prefix']
            return make_source(record['id'], data[prefix + '_t'], data[prefix + '_P'],
                               data[prefix + '_V'], record['mu_ref'], reference['g'])
        sources = [source(record) for record in reference['fit_sources']]
        fitted = fit_envelope(sources, reference['fit_settings'])
        changed = differences(fitted, reference['expected_candidates'], 'fit')
        validation = {}
        for record in reference['validation_sources']:
            measured = source(record)
            checks = {form: strict_check(measured['under'], measured['w'], form, fitted, reference['k'])
                      for form in ('L', 'C')}
            for form in checks:
                changed += differences(checks[form], record['expected']['forms'][form]['check'], record['id'] + '/' + form)
            validation[record['id']] = checks
    write_json(out / 'measurements.json', {'fit': fitted, 'validation': validation})
    return {'passed': not changed, 'fit_coasts': len(sources), 'validation_coasts': len(validation), 'differences': changed}


def rotation(out):
    from reproduce.physics import projected_rate, rotation_tail
    reference = read_reference('rotation')
    parameters = reference['expected_parameters'].copy()
    angular_max = roll_max = 0.
    selected = 0
    with np.load(REFERENCE / 'rotation_measurements.npz', allow_pickle=False) as arrays:
        for row in reference['coasts']:
            if not row['selected']:
                continue
            prefix = row['prefix']
            time, velocity = arrays[prefix + '_t'], arrays[prefix + '_w']
            tail = rotation_tail(time, projected_rate(velocity, parameters['maximum_tilt']))
            angular_max = max(angular_max, float(np.max(tail)))
            roll_max = max(roll_max, float(np.max(np.linalg.norm(velocity[:, :2], axis=1))))
            selected += 1
    parameters['roll_speed_cap'] = float(np.nextafter(parameters['k'] / .8 * roll_max, np.inf))
    parameters['theta_budget'] = float(np.nextafter(parameters['k'] / .8 * angular_max, np.inf))
    changed = differences(parameters, reference['expected_parameters'])
    write_json(out / 'measurements.json', {'parameters': parameters, 'selected_coasts': selected})
    return {'passed': not changed, 'input_coasts': len(reference['coasts']),
            'selected_coasts': selected, 'differences': changed}


def friction(out):
    from env.safety import reference_friction
    from friction_estimator import FrictionEstimator
    from reproduce.calibration import CalibSetup, load_calibration_config
    from reproduce.friction import PROTOCOL, calibration_states, score, offline_acceptance
    cfg = load_env_config()
    original = read_reference('calibration_elliptic')['launches']
    setup = CalibSetup.build(cfg, load_calibration_config()['friction'], 'elliptic')
    data = mujoco.MjData(setup.model)
    reset_to_start(setup.model, data, setup.ids, cfg, np.asarray(setup.fcfg['arm_q']))
    tip = data.site_xpos[setup.ids.tip_site].copy()
    if tip[2] <= .10:
        raise RuntimeError('sensor replay requires the recorded vertically separated parked tip')
    trials = []
    with np.load(REFERENCE / 'calibration_elliptic.npz', allow_pickle=False) as traces:
        for repetition in range(PROTOCOL['noise_repetitions']):
            for mu in sorted({float(row['mu']) for row in original}):
                estimator = FrictionEstimator()
                truth = reference_friction(mu, REPO_ROOT / cfg['params']['mu_eff_map'])
                checkpoints, ids = [], []
                for index, launch in enumerate(original):
                    if float(launch['mu']) != mu:
                        continue
                    name = f'run{index:03d}'
                    trace = {key: traces[name + '_' + key] for key in ('t', 'x', 'y', 'wz')}
                    before = len(estimator.segments)
                    for state in calibration_states(trace, cfg['perception'], cfg['sim']['timestep'], tip,
                            PROTOCOL['noise_seed_base'] + repetition * 1000 + index):
                        estimator.update(state)
                    estimator.end_stream()
                    for offset, segment in enumerate(estimator.segments[before:]):
                        ids.append(name)
                        checkpoint = before + offset + 1
                        if checkpoint in PROTOCOL['checkpoints']:
                            checkpoints.append(score(segment['posterior_after'], truth, checkpoint, ids))
                trials.append({'repetition': repetition, 'pair_mu_evaluator_only': mu,
                    'segments': len(estimator.segments), 'distinct_accepted_launches': len(set(ids)),
                    'checkpoints': checkpoints, 'status': 'ASSESSED' if len(estimator.segments) >= 3 else 'INSUFFICIENT_DATA',
                    'final': estimator.estimate()})
    expected = read_reference('friction_offline')
    accepted = offline_acceptance(trials, [])
    changed = differences(trials, expected['trials']) + differences(accepted, expected['gate'])
    write_json(out / 'measurements.json', {'trials': trials, 'gate': accepted})
    return {'passed': not changed, 'sensor_streams': 1100, 'trials': len(trials), 'differences': changed}


def figures(out):
    from reproduce.figures import (outcome_plot, training_plot, safety_plots, write_tables,
        friction_figure, release_figure, overshoot_figure)
    baseline, ppo = read_reference('baseline'), read_reference('ppo')
    release = read_reference('release_complete')
    from eval.metrics import summarize
    baseline_tables, ppo_tables = summarize(baseline['episodes']), summarize(ppo['episodes'])
    assert baseline_tables == baseline['tables'] and ppo_tables == ppo['tables']
    tables = baseline_tables + ppo_tables
    write_tables(out, tables)
    outcome_plot(out, tables)
    training_plot(out, {seed: {} for seed in ('12100', '12101', '12102')})
    safety_plots(out, baseline['episodes'] + ppo['episodes'])
    friction_figure(out, baseline['episodes'])
    release_figure(out, REFERENCE, release, 'complete_031')
    overshoot_figure(out, release)
    for name in ('friction_ratio', 'annotated_release', 'overshoot'):
        (out / ('baseline_' + name + '.png')).write_bytes((out / (name + '.png')).read_bytes())
    expected = read_reference('reported')
    from reproduce.figures import html_report
    html_report(out, list(expected['figures']))
    csv_match = sha256_file(out / 'all_metrics.csv') == expected['metrics_csv_sha256']
    images = {name: sha256_file(out / name) == digest for name, digest in expected['figures'].items()}
    return {'passed': csv_match and all(images.values()), 'metric_rows': len(tables),
            'metrics_csv_exact': csv_match, 'figures_exact': images,
            'inputs': 'archived scientific measurements, including historical timing samples'}


def release(mode, out, workers):
    from reproduce.releases import worker_init, collect_one, gate, load_model
    reference = read_reference('release_' + mode)
    cfg, limits = reference['config'], reference['limits']
    cfg['candidate'] = 'data/calibration/rotation_envelope.json'
    cfg['candidate_sha256'] = sha256_file(REPO_ROOT / cfg['candidate'])
    mapped = {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn'),
            initializer=worker_init, initargs=(cfg, limits, str(out))) as pool:
        pending = [pool.submit(collect_one, (spec, reference['selected_fixtures'][spec['case_id']]))
                   for spec in reference['manifest']]
        for future in as_completed(pending):
            row = future.result(); mapped[row['case_id']] = row
    rows = [mapped[spec['case_id']] for spec in reference['manifest']]
    accepted = gate(rows, [], mode, limits, load_model(cfg))
    changed = differences(rows, reference['cases']) + differences(accepted, reference['gate'])
    write_json(out / 'measurements.json', {'gate': accepted, 'cases': rows,
        'fixed_selected_fixtures': True, 'fixture_selection_repeated': False})
    return compare_releases(mode, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', required=True, choices=['all', 'baseline', 'ppo', 'ppo-validation', 'calibration', 'contact',
        'arm', 'coast', 'rotation', 'friction', 'figures', 'release-fresh', 'release-complete'])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--compare-existing', type=Path)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    verified_inputs = verify_inputs()
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / 'inputs.json', {**run_metadata(), 'source_hashes': source_hashes(),
        'verified_scientific_files': verified_inputs, 'suite': args.suite, 'workers': args.workers})
    suites = ['calibration', 'arm', 'contact', 'coast', 'rotation', 'friction', 'baseline', 'ppo-validation', 'ppo', 'release-fresh',
              'release-complete', 'figures'] if args.suite == 'all' else [args.suite]
    results = {}
    for suite in suites:
        out = args.output / suite
        if suite in ('baseline', 'ppo', 'ppo-validation'):
            if args.compare_existing is not None:
                path = args.compare_existing
            else:
                path = out
                if suite == 'baseline':
                    from eval.run_eval import run
                    run(path, workers=args.workers)
                else:
                    from eval.trained_ppo import run
                    run(REPO_ROOT / 'policies/index.json', path, workers=args.workers,
                        validation=suite == 'ppo-validation')
            results[suite] = compare_evaluation(suite.replace('-', '_'), path)
        elif suite.startswith('release-') and args.compare_existing is not None:
            results[suite] = compare_releases(suite.split('-')[1], args.compare_existing)
        else:
            out.mkdir()
            if suite.startswith('release-'):
                results[suite] = release(suite.split('-')[1], out, args.workers)
            else:
                results[suite] = globals()[suite](out)
        print(json.dumps({suite: results[suite]}, indent=2), flush=True)
        write_json(args.output / (suite + '_verification.json'), results[suite])
        if not results[suite]['passed']:
            raise RuntimeError(suite + ' did not reproduce the reference')
    write_json(args.output / 'verification.json', {'passed': all(row['passed'] for row in results.values()),
        'results': results, 'timing_equality_required': False})


if __name__ == '__main__':
    main()
