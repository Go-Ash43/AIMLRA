"""Declared sensitivity aggregation retains incomplete cells and dependent policies."""
import json
from collections import OrderedDict

import pytest

from edgeslide_ext import matched as m
from edgeslide_ext.figures import sensitivity_panels, sensitivity_figure


def test_generic_family_inference():
    assert m.normalize_case('trained_seed_12102_B3_eval_id_3000')['family'] == 'ppo'
    assert m.infer_family(dict(controller='Oracle')) == 'mppi'
    with pytest.raises(ValueError):
        m.infer_family(dict(controller='unknown'))


def test_sensitivity_keeps_errors_missing_and_policies_separate(tmp_path):
    declared, rows = OrderedDict(), {}
    for ts in (12100,12101,12102):
        for i, ev in enumerate(('success','execution_error','missing')):
            c=dict(family='ppo',split='eval_id',seed=3000+i,training_seed=ts)
            k=m.case_key(c); declared[k]=c
            if ev != 'missing': rows[k]=dict(c,event=ev,placement_error=.01,steps=10,filter_interventions=2)
    src=m.Source('fixed',declared,rows,dict(path='relative/run'))
    result=m.sensitivity_rows([(src,.08,'fixed-mu filter'), (src,None,'adaptive (no fixed mu)')])
    assert len(result) == 12
    assert {r['training_seed'] for r in result} == {12100,12101,12102}
    for r in result:
        assert r['n_declared'] == 3
        assert (r['successes'],r['execution_errors'],r['missing']) == (1,1,1)
        assert r['interventions_per_1000_controls'] == pytest.approx(200)
        assert r['placement_error_cases'] == 2
    panels=sensitivity_panels(result)
    assert len(panels) == 3 and all(len(rows)==2 for _,rows in panels)
    out=tmp_path/'sensitivity.json'; out.write_text(json.dumps(dict(rows=result)))
    sensitivity_figure(tmp_path,tmp_path/'figure.png')
    assert (tmp_path/'figure.png').stat().st_size > 1000


def test_mu_from_protocol_and_oracle_label(tmp_path):
    p=tmp_path/'protocol.json'
    p.write_text(json.dumps(dict(variant='fixed005',variant_definition=dict(fixed_effective_mu=.05))))
    assert m.run_mu(tmp_path)[0] == .05
    p.write_text(json.dumps(dict(variant='adaptive')))
    assert m.run_mu(tmp_path)[0] is None
    assert 'different method' in m.ORACLE_METHOD and 'MPPI only' in m.ORACLE_METHOD
