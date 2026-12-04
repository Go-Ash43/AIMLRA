"""Scientific animation tests: selection, timing, projection and exact-evidence rejection."""
import json
import numpy as np
import pytest
from edgeslide_ext import animations as a


def test_selection_is_smallest_matching_scene_and_policy():
    left=[dict(split='eval_id',seed=s,training_seed=12102,event='success') for s in [3023,3021,3000]]
    right=[dict(r,event='fall' if r['seed']!=3000 else 'timeout') for r in left]
    x,y,n=a.pick_pair(left,right,split='eval_id',events=('success','fall'),training_seed=12102)
    assert x['seed']==y['seed']==3021 and n==2
    with pytest.raises(ValueError):a.pick_pair(left,right,split='eval_id',events=('success','fall'),training_seed=12100)


def test_common_timeline_retains_both_terminal_instants():
    times=a.display_times([.12,.32])
    assert times==[0.,.08,.12,.16,.24,.32]
    assert sum(round((b-x)*1000) for x,b in zip(times,times[1:]))==320


def test_planar_projection_retains_roll_and_pitch():
    centre=np.array([.5,.1,0.]);half=np.array([.09,.06,.0125])
    flat=a.projected_box(centre,np.eye(3),half)
    np.testing.assert_allclose(np.ptp(flat,axis=0),[.18,.12])
    # A quarter-turn about x changes the projected y extent to the physical thickness.
    rotation=np.array([[1,0,0],[0,0,-1],[0,1,0]])
    tilted=a.projected_box(centre,rotation,half)
    np.testing.assert_allclose(np.ptp(tilted,axis=0),[.18,.025])


def test_verification_excludes_only_timing_and_rejects_physical_change(tmp_path):
    orig=tmp_path/'orig';replay=tmp_path/'replay';orig.mkdir();replay.mkdir()
    row=dict(case_id='x',event='timeout',steps=2,wall_seconds=1.)
    (orig/'summary.json').write_text(json.dumps(dict(episodes=[row])))
    values=dict(t=np.array([.04,.08]),u_applied=np.zeros((2,2)),plan_ms=np.ones(2))
    np.savez(orig/'x.npz',**values);np.savez(replay/'x.npz',**dict(values,plan_ms=np.ones(2)*10))
    report=a.scientific_check(orig,replay,'x',dict(row,wall_seconds=20.))
    assert report['scientific_arrays_verified']==2
    changed=values['u_applied'].copy();changed[1,0]=1e-15
    np.savez(replay/'x.npz',**dict(values,u_applied=changed))
    with pytest.raises(RuntimeError,match='trajectory/u_applied'):a.scientific_check(orig,replay,'x',row)
