"""Synthetic matched attribution checks: event direction and logged evidence, not causation."""
import json
from collections import OrderedDict

import numpy as np
import pytest

from edgeslide_ext import attribution as a, matched as m


def trace():
    return dict(t=np.arange(5) * .04, u_applied=np.zeros((5, 2)), u_rate_limited=np.zeros((5, 2)),
                slab_pose_true=np.zeros((5, 3)), slab_vel_true=np.zeros((5, 3)),
                overhang_true=np.linspace(.01, .03, 5), filter_status=np.array(['safe'] * 5),
                filter_active=np.ones(5, bool), filter_contact_guard=np.array([1, 0, 0, 0, 0], bool),
                contact_true=np.array([1, 1, 0, 0, 0], bool))


def source(path, label, events):
    path.mkdir()
    declared, rows = OrderedDict(), {}
    for i, ev in enumerate(events):
        c = dict(family='ppo', controller=label, split='eval_id', seed=3000+i, training_seed=12102,
                 case_id=f'{label}_{i}')
        k = m.case_key(c); declared[k] = c
        if ev != 'missing':
            rows[k] = dict(c, event=ev, steps=5, fall_attribution={'last_coast_safe_time': .04})
            arr = trace()
            if label == 'N3':
                arr['u_applied'][1:, 0] = .01
                arr['slab_pose_true'][2:, 0] = .001
            np.savez(path / (c['case_id'] + '.npz'), **arr)
    return m.Source(label, declared, rows, dict(path=str(path)))


def test_exact_divergence_and_intervention_tolerance():
    x = np.zeros((4, 2)); y = x.copy(); y[2, 1] = 1e-15
    assert a.first_difference(x, y) == 2
    assert a.first_difference(x, x[:2]) is None
    assert a.first_difference(None, x) is None
    arr = trace(); arr['u_applied'][1, 0] = 1e-13
    assert a.first_filter_modification(arr) is None
    arr['u_applied'][3, 0] = 1e-9
    assert a.first_filter_modification(arr) == 3


def test_changed_pairs_and_overlapping_flags(tmp_path):
    left = source(tmp_path/'b3', 'B3', ['success', 'fall', 'timeout', 'success'])
    right = source(tmp_path/'n3', 'N3', ['fall', 'success', 'timeout', 'missing'])
    cases, arrays = a.attribute(left, right)
    assert [c['transition_class'] for c in cases] == ['fall_introduced','fall_prevented','unchanged','success_lost']
    assert cases[0]['success_lost'] and cases[1]['success_gained']
    ev = cases[0]
    assert ev['first_command_divergence_step'] == 1 and ev['first_state_divergence_step'] == 2
    assert ev['first_command_divergence_time_s'] == pytest.approx(.04)
    assert ev['b_first_filter_modification_time_s'] == pytest.approx(.04)
    assert ev['fall_last_coast_safe_time'] == .04
    assert ev['fall_side_last_true_contact_time_s'] == .04
    assert ev['fall_side_contact_guard_controls'] == 1
    assert ev['fall_side'] == 'N3'
    assert cases[3]['b_npz'] is False
    assert len(arrays) == 2
    summary = a.summary_rows(cases)[0]
    assert summary['n_declared'] == 4 and summary['class_fall_introduced'] == 1
    assert summary['success_lost_flags'] == 2
    assert summary['fall_introduced_with_b_filter_modification_before_fall'] == 1
    figures = a.group_figures(arrays, tmp_path, 'B3', 'N3')
    assert len(figures) == 1
    assert a.group_figures(arrays, tmp_path, 'B3', 'N3', max_cases=1) == []


def test_attribution_rejects_different_declared_cohorts(tmp_path):
    left=source(tmp_path/'a','B3',['success'])
    right=source(tmp_path/'b','N3',['success','success'])
    with pytest.raises(ValueError, match='identical declared'):
        a.attribute(left,right)


def test_cli_emits_complete_pair_denominator(tmp_path):
    left=source(tmp_path/'a','B3',['success','timeout'])
    right=source(tmp_path/'b','N3',['fall','timeout'])
    for src in (left,right):
        p=src.meta['path']
        from pathlib import Path
        Path(p,'protocol.json').write_text(json.dumps(dict(family='ppo',manifest=list(src.declared.values()))))
        Path(p,'summary.json').write_text(json.dumps(dict(episodes=list(src.rows.values()))))
    out=tmp_path/'out'
    assert a.main(['--a',left.meta['path'],'--b',right.meta['path'],'--output',str(out)]) == 0
    data=json.loads((out/'attribution_summary.json').read_text())
    assert data['meta']['pairs'] == 2 and data['meta']['changed_pairs'] == 1
    assert len((out/'attribution_all_pairs.csv').read_text().splitlines()) == 3
