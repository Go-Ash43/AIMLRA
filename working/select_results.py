"""Build portable publication exports under runs/analysis/publication, then copy selections.

Run after compute only: python select_results.py --workspace WORKSPACE
This script is workspace orchestration, not part of the controller or estimator.
"""
import argparse
import csv
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path


def read_json(path):
    return json.loads(path.read_text())


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, sort_keys=True) if isinstance(v, (dict,list)) else v
                             for k,v in row.items()})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace',type=Path,required=True)
    args=parser.parse_args()
    w=args.workspace.resolve(); analysis=w/'runs/analysis'; stage=analysis/'publication'; stage.mkdir(exist_ok=True)
    if any(stage.iterdir()): raise FileExistsError('publication staging is not empty')
    target=w/'extensions/results'; target.mkdir(exist_ok=True)
    if any(target.iterdir()): raise FileExistsError('publication results is not empty')
    selected=[]
    def export(src, name, description):
        src=analysis/src; dest=stage/name
        if src.suffix == '.png':
            shutil.copyfile(src,dest)
        else:
            # Portable provenance: retain original rows/metadata, relativize workspace references only.
            protocol=read_json(w/'runs/main/mppi_adaptive/protocol.json')
            recorded_workspace=str(Path(protocol['extension']['freeze_file']).parents[2])
            text=src.read_text().replace(str(w)+'/', '').replace(recorded_workspace+'/', '')
            v1=read_json(w/'runs/main/mppi_adaptive/protocol.json')['edge_slide_v1']
            text=text.replace(v1, '$EDGE_SLIDE_V1')
            if '/home/' in text or '/tmp/' in text:
                raise ValueError(f'unexpected absolute path in {src}')
            dest.write_text(text)
        selected.append(dict(file=name,source=str(src.relative_to(w)),selection=description,
                             sha256=hashlib.sha256(dest.read_bytes()).hexdigest()))
    for src,name,desc in [
        ('matched/matched_aggregate.csv','ablation_matched.csv','all family/split, policy and descriptive pooled rows'),
        ('diagnostics/rejection_summary.csv','estimator_rejections.csv','all diagnostic summary rows; pooled marked descriptive'),
        ('diagnostics/progress_summary.csv','timeout_progress.csv','all outcome/progress summary rows; pooled marked descriptive'),
        ('diagnostics/label_rules.json','diagnostic_label_rules.json','deterministic labels, not causal mechanisms'),
        ('diagnostics/plots/selection.json','diagnostic_plot_selection.json','predeclared representative-trace selection rule'),
        ('bound_geometry/threshold.csv','bound_thresholds.csv','all declared mu/yaw grid rows'),
        ('bound_geometry/endpoint_summary.json','bound_endpoint_summary.json','all adaptive endpoint groups'),
        ('sensitivity/sensitivity.csv','sensitivity.csv','all declared settings plus adaptive, fixed005, separate archived Oracle'),
        ('timing/timing_table.csv','timing.csv','all sources separately; workspace source paths made relative'),
        ('b3_vs_n3/matched_aggregate.csv','b3_vs_n3_matched.csv','all matched policy/split rows; pooled descriptive'),
        ('attribution/attribution_summary.csv','fall_attribution_summary.csv','every policy and split plus descriptive ID+OOD totals'),
        ('attribution/attribution_cases.csv','outcome_transition_evidence.csv','all changed outcomes, including overlapping fall/success flags'),
        ('attribution/attribution_all_pairs.csv','b3_vs_n3_all_pairs.csv','all 240 declared pairs, unchanged outcomes retained'),
    ]:
        export(Path(src),name,desc)
    for directory,pattern in [('figures','*.png'),('figures_sensitivity','*.png'),('attribution','*.png'),('diagnostics/plots','*.png')]:
        for src in sorted((analysis/directory).glob(pattern)):
            export(src.relative_to(analysis),src.name,'all figures from the documented deterministic selection rules')
    coverage=[]
    run_dirs=sorted((w/'runs/main').iterdir())+sorted((w/'runs/sweep').iterdir())+sorted((w/'runs/timing').iterdir())+[w/'runs/b3/ppo_B3']
    for run in run_dirs:
        protocol=read_json(run/'protocol.json'); summary=read_json(run/'summary.json')
        declared=protocol['manifest']; rows=summary['episodes']
        ids=[r['case_id'] for r in rows]; declared_ids=[r['case_id'] for r in declared]
        assert Counter(ids)==Counter(declared_ids) and len(ids)==len(set(ids))
        events=Counter(r['event'] for r in rows)
        missing_npz=sum(not (run/(i+'.npz')).is_file() for i in ids)
        assert summary['coverage_passed'] and summary['errors']==0 and not missing_npz
        coverage.append(dict(run=str(run.relative_to(w)),declared=len(declared),completed=len(rows),
                             missing_trajectories=missing_npz,execution_errors=summary['errors'],
                             successes=events['success'],falls=events['fall'],timeouts=events['timeout'],
                             link_collisions=events['link_collision'],coverage_passed=summary['coverage_passed'],
                             source_hashes_unchanged=summary.get('source_hashes_unchanged','checked by original runner'),
                             extension_hashes_unchanged=summary.get('extension_hashes_unchanged','original v1 runner'),
                             wall_seconds=summary['wall_seconds']))
    write_csv(stage/'coverage.csv',coverage)
    comparisons=[]; per_cases=[]
    for report_file in sorted((analysis/'sweep_compare').glob('*/variant_comparison.json')):
        report=read_json(report_file)
        assert report['cases_paired']==report['cases_adaptive']==report['cases_fixed']
        assert report['protocol_checks']['source_digest_matches']
        comparisons.append(dict(run=report_file.parent.name,family=report['family'],mu=report['fixed_effective_mu'],
                                pairs=report['cases_paired'],physical_identical=report['cases_physical_identical'],
                                outcome_changed=report['cases_event_changed'],event_transitions=report['event_transitions'],
                                source_digest_matches=report['protocol_checks']['source_digest_matches'],
                                extension_digest_matches=report['protocol_checks']['extension_digest_matches']))
        for c in report['per_case']:
            per_cases.append(dict(run=report_file.parent.name,mu=report['fixed_effective_mu'],
                                  **{k:c.get(k) for k in ('family','split','seed','training_seed','case_id','event_adaptive',
                                      'event_fixed','event_changed','physical_identical','first_divergence_step')}))
    write_csv(stage/'sweep_comparison_summary.csv',comparisons)
    write_csv(stage/'sweep_first_divergence.csv',per_cases)
    validation=[]
    for name in ['validate_mppi_adaptive.json','validate_ppo_adaptive.json','validate_ppo_B3.json']:
        r=read_json(analysis/name)
        assert r['passed'] and r['cases']==r['cases_passed']
        validation.append({k:r[k] for k in ('family','reference','cases','cases_passed','passed','coverage_passed')}
                          | dict(source='runs/analysis/'+name))
    write_csv(stage/'reference_validation.csv',validation)
    for name in ('coverage.csv','sweep_comparison_summary.csv','sweep_first_divergence.csv','reference_validation.csv'):
        src=stage/name
        selected.append(dict(file=name,source=str(src.relative_to(w)),selection='complete publication summary of declared runs',
                             sha256=hashlib.sha256(src.read_bytes()).hexdigest()))
    meta=dict(note='Selected files are copied from this publication staging directory; no raw trajectories or logs are included.',
              path_rule='workspace paths relativized; original raw provenance remains in runs/analysis',
              selected=selected,declared_run_episodes=sum(r['declared'] for r in coverage),
              execution_errors=sum(r['execution_errors'] for r in coverage),missing_trajectories=sum(r['missing_trajectories'] for r in coverage))
    (stage/'selection.json').write_text(json.dumps(meta,indent=2)+'\n')
    for src in stage.iterdir(): shutil.copyfile(src,target/src.name)
    print(json.dumps({k:v for k,v in meta.items() if k!='selected'},indent=2))
    print('selected files',len(list(target.iterdir())))


if __name__=='__main__':
    main()
