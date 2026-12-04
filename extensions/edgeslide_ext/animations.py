"""Verified paired MuJoCo 3D and planar-projection animations of recorded evaluations.

Selection uses explicit outcome predicates followed by the smallest scene seed. Replays use the
unchanged v1 episode runners and the extension's declared filter substitutions. Every scientific
row field and every non-timing trajectory array is checked against the selected recorded run.
Rendering never advances physics and never feeds evaluator truth to the controller.
"""
from __future__ import annotations

import argparse
from bisect import bisect_right
import gc
import hashlib
import itertools
import json
from pathlib import Path
import tempfile

import mujoco
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import ConvexHull

import edgeslide_ext
from edgeslide_ext import ablation
from edgeslide_ext.freeze import check_freeze
from reproduce.common import array_digest, differences, is_timing
from reproduce.render import font


def read_json(path):
    return json.loads(Path(path).read_text())


def key(row):
    return row['split'], int(row['seed']), row.get('training_seed')


def pick_pair(rows_a, rows_b, *, split, events, training_seed=None):
    """Smallest scene seed satisfying a declared transition predicate; policies never pooled."""
    aa={key(r):r for r in rows_a};bb={key(r):r for r in rows_b}
    candidates=[k for k in aa if k in bb and k[0]==split
                and (training_seed is None or k[2]==training_seed)
                and (aa[k]['event'],bb[k]['event'])==tuple(events)]
    if not candidates:
        raise ValueError('no case satisfies the declared animation predicate')
    chosen=min(candidates,key=lambda k:(k[1],-1 if k[2] is None else k[2]))
    return aa[chosen],bb[chosen],len(candidates)


SELECTIONS=(
 ('mppi_identical_timeout','Adaptive and fixed 0.05: the same timeout',
  'main/mppi_adaptive','main/mppi_fixed005','MPPI adaptive N2','MPPI fixed mu=0.05',
  'eval_id',('timeout','timeout'),None),
 ('mppi_sensitivity_completion','Declared friction sensitivity: timeout to success',
  'main/mppi_adaptive','sweep/mppi_mu0p080','MPPI adaptive N2','MPPI fixed mu=0.08',
  'eval_id',('timeout','success'),None),
 ('mppi_ood_fall','OOD friction sensitivity: success and fall',
  'sweep/mppi_mu0p080','sweep/mppi_mu0p200','MPPI fixed mu=0.08','MPPI fixed mu=0.20',
  'eval_ood',('success','fall'),None),
 ('ppo_introduced_id_fall','Matched PPO: a fall introduced under N3',
  'b3/ppo_B3','main/ppo_adaptive','PPO B3 / policy 12102','PPO N3 / policy 12102',
  'eval_id',('success','fall'),12102),
 ('ppo_prevented_ood_fall','Matched PPO: fall prevented, placement unfinished',
  'b3/ppo_B3','main/ppo_adaptive','PPO B3 / policy 12100','PPO N3 / policy 12100',
  'eval_ood',('fall','timeout'),12100),
 ('ppo_sensitivity_completion','PPO friction sensitivity: timeout to success',
  'main/ppo_adaptive','sweep/ppo_mu0p080','PPO adaptive / policy 12100','PPO mu=0.08 / policy 12100',
  'eval_id',('timeout','success'),12100),
)


def selection_manifest(root):
    root=Path(root)
    groups=[]
    for name,title,run_a,run_b,label_a,label_b,split,events,seed in SELECTIONS:
        a,b,n=pick_pair(read_json(root/'runs'/run_a/'summary.json')['episodes'],
                        read_json(root/'runs'/run_b/'summary.json')['episodes'],
                        split=split,events=events,training_seed=seed)
        groups.append(dict(name=name,title=title,split=split,scene_seed=a['seed'],training_seed=seed,
            selection_rule='smallest scene seed satisfying the stated split, policy and ordered outcome pair',
            ordered_outcomes=list(events),eligible_pairs=n,
            cases=[dict(run='runs/'+run_a,case_id=a['case_id'],label=label_a,event=a['event']),
                   dict(run='runs/'+run_b,case_id=b['case_id'],label=label_b,event=b['event'])]))
    return dict(interpretation='Illustrations selected after observing outcomes; not a new evaluation cohort or unbiased frequency estimate.',
                playback='1x simulation time; 80 ms display interval with both terminal instants retained; final image held 1 s',
                views=dict(three_d='MuJoCo perspective rendering of the replayed physical state',
                           planar='orthographic x-y projection of the actual 3D slab box; true COM, tip and object-centre trail'),
                groups=groups)


def display_times(end_times,interval=.08):
    stop=max(end_times)
    return sorted({round(float(t),8) for t in np.arange(0,stop+1e-8,interval)} |
                  {round(float(t),8) for t in end_times})


def projected_box(centre,rotation,half_size):
    """Convex x-y silhouette of all eight physical box corners (roll/pitch retained)."""
    offsets=np.array(list(itertools.product((-1.,1.),repeat=3)))*np.asarray(half_size)
    xy=(offsets@np.asarray(rotation).T+np.asarray(centre))[:,:2]
    return xy[ConvexHull(xy).vertices]


def scientific_check(recorded_run,replayed_dir,case_id,replayed_row):
    expected=next(r for r in read_json(Path(recorded_run)/'summary.json')['episodes'] if r['case_id']==case_id)
    ignored={'policy_bundle','npz_sha256','ablation_variant','error'}
    a={k:v for k,v in replayed_row.items() if k not in ignored}
    b={k:v for k,v in expected.items() if k not in ignored}
    changed=differences(a,b,'episode')
    checked=0
    with np.load(Path(recorded_run)/(case_id+'.npz'),allow_pickle=False) as original, \
         np.load(Path(replayed_dir)/(case_id+'.npz'),allow_pickle=False) as replay:
        fields={k for k in original.files if not is_timing(k)}
        if fields!={k for k in replay.files if not is_timing(k)}: changed.append('scientific array field set differs')
        for name in sorted(fields):
            checked+=1
            if name not in replay.files or array_digest(original[name])!=array_digest(replay[name]):
                changed.append('trajectory/'+name)
    if changed:
        raise RuntimeError('rendered replay differs from recorded evidence: '+repr(changed[:20]))
    return dict(case_id=case_id,event=expected['event'],steps=expected['steps'],
                scientific_arrays_verified=checked,scientific_rows_exact=True,
                recorded_npz_sha256=hashlib.sha256((Path(recorded_run)/(case_id+'.npz')).read_bytes()).hexdigest(),
                timing_compared=False)


def viewport(root,cases):
    poses=[]
    for case in cases:
        with np.load(Path(root)/case['run']/(case['case_id']+'.npz'),allow_pickle=False) as z:
            poses.append(z['slab_pose_true'][:,:2])
    xy=np.concatenate(poses)
    return (min(.30,float(xy[:,0].min())-.14),max(.96,float(xy[:,0].max())+.14),
            min(-.20,float(xy[:,1].min())-.14),max(.20,float(xy[:,1].max())+.14))


def planar_frame(core,trail,bounds,width,height,color):
    image=Image.new('RGB',(width,height),'#ffffff');draw=ImageDraw.Draw(image)
    xmin,xmax,ymin,ymax=bounds
    scale=min((width-70)/(xmax-xmin),(height-65)/(ymax-ymin))
    x0=(width-scale*(xmax-xmin))/2
    y0=(height-scale*(ymax-ymin))/2-8
    def pix(point): return (x0+(point[0]-xmin)*scale,y0+(ymax-point[1])*scale)
    edge=core.cfg['counter']['x_max']
    lo,hi=core.episode['band']
    support=[pix((xmin,ymax)),pix((edge,ymin))]
    draw.rectangle(support,fill='#eef2f6')
    draw.rectangle([pix((edge+lo,ymax)),pix((edge+hi,ymin))],fill='#d4eddc')
    for x in np.arange(np.ceil(xmin/.1)*.1,xmax,.1):
        draw.line([pix((x,ymin)),pix((x,ymax))],fill='#dce2e8')
        px,py=pix((x,ymin));draw.text((px-10,py+5),f'{x:.1f}',fill='#536173',font=font(11))
    for y in np.arange(np.ceil(ymin/.1)*.1,ymax,.1):
        draw.line([pix((xmin,y)),pix((xmax,y))],fill='#dce2e8')
        px,py=pix((xmin,y));draw.text((px-31,py-6),f'{y:.1f}',fill='#536173',font=font(11))
    draw.line([pix((edge,ymin)),pix((edge,ymax))],fill='#172c43',width=2)
    if len(trail)>1: draw.line([pix(p) for p in trail],fill=color,width=2)
    geom=core.ids.slab_geom
    hull=projected_box(core.data.geom_xpos[geom],core.data.geom_xmat[geom].reshape(3,3),core.model.geom_size[geom])
    draw.polygon([pix(p) for p in hull],fill=color,outline='#172c43',width=2)
    com=core.data.xipos[core.ids.slab_body,:2];tip=core.data.site_xpos[core.ids.tip_site,:2]
    for point,r,fill in [(com,4,'#172c43'),(tip,5,'#ffffff')]:
        x,y=pix(point);draw.ellipse((x-r,y-r,x+r,y+r),fill=fill,outline='#172c43',width=2)
    draw.text((width-76,height-22),'x (m)',fill='#172c43',font=font(12))
    draw.text((6,7),'y (m)',fill='#172c43',font=font(12))
    draw.text((12,height-21),'dot: true COM   ring: fingertip',fill='#536173',font=font(11))
    return image


def render_case(root,case,times,bounds,temp_dir,width,height,color):
    run=Path(root)/case['run'];protocol=read_json(run/'protocol.json')
    spec=dict(next(s for s in protocol['manifest'] if s['case_id']==case['case_id']))
    family='ppo' if spec.get('training_seed') is not None else 'mppi'
    _,_,initargs,_=ablation.build_manifest(family,training_seeds=[spec['training_seed']] if family=='ppo' else None)
    variant=protocol.get('variant','adaptive')
    ablation.worker_initializer(family,variant,False,initargs,protocol.get('fixed_effective_mu'))
    runner=ablation.family_module(family);core=runner._core
    if family=='ppo': spec['policy_bundle']=str(edgeslide_ext.V1_ROOT/'policies'/f"seed_{spec['training_seed']}")
    frames=[];trail=[];renderer=None;wanted=set(times)
    camera=mujoco.MjvCamera();mujoco.mjv_defaultCamera(camera)
    camera.azimuth=125.;camera.elevation=-28.;camera.distance=1.65
    camera.lookat[:]=[.48,0.,.15]
    original_reset,original_step=core.reset,core.step
    def capture(t,event):
        nonlocal renderer
        xy=core.data.xpos[core.ids.slab_body,:2].copy();trail.append(xy)
        if round(float(t),8) not in wanted:return
        if renderer is None:renderer=mujoco.Renderer(core.model,height=height,width=width)
        renderer.update_scene(core.data,camera=camera)
        visual=Image.fromarray(renderer.render().copy())
        planar=planar_frame(core,trail,bounds,width,height,color)
        rec=core.last_record if t>0 else {}
        frames.append(dict(t=round(float(t),8),event=event,three_d=visual,planar=planar,
            overhang=float(rec.get('overhang_true',core.true_info()['overhang'])),
            speed=float(np.linalg.norm(rec.get('slab_vel_true',np.zeros(3))[:2])),
            contact=bool(rec.get('contact_true',False))))
    def reset(*args,**kwargs):
        state=original_reset(*args,**kwargs);capture(0.,'start');return state
    def step(*args,**kwargs):
        tr=original_step(*args,**kwargs);capture(tr.state['t'],tr.info['event']);return tr
    core.reset,core.step=reset,step
    try: row=ablation.run_case(spec,temp_dir)
    finally:
        core.reset,core.step=original_reset,original_step
        if renderer is not None:renderer.close()
        for policy in getattr(runner,'_policies',{}).values():policy.close()
    if row.get('event')=='execution_error':raise RuntimeError(row.get('error','replay execution error'))
    report=scientific_check(run,temp_dir,spec['case_id'],row)
    return frames,report


def write_gif(group,records,times,view,path,width,height):
    images=[]
    for t in times:
        canvas=Image.new('RGB',(width*len(records),height+158),'#f8fafc');draw=ImageDraw.Draw(canvas)
        draw.text((12,8),group['title'],fill='#172c43',font=font(18))
        for panel,(case,frames) in enumerate(zip(group['cases'],records)):
            idx=max(0,bisect_right([f['t'] for f in frames],t+1e-9)-1);f=frames[idx];x=panel*width
            status='running' if f['event'] in ('none','start') else f['event']
            held=t>frames[-1]['t']+1e-9
            draw.text((x+12,36),case['label'],fill='#172c43',font=font(16))
            draw.text((x+12,59),f"t={f['t']:.2f} s | {status}"+(' | final held' if held else ''),
                      fill='#b42318' if status=='fall' else '#172c43',font=font(14))
            canvas.paste(f[view],(x,84))
            draw.text((x+12,height+93),f"Overhang {1000*f['overhang']:.1f} mm | speed {f['speed']:.3f} m/s",
                      fill='#172c43',font=font(13))
            draw.text((x+12,height+114),f"{group['split']} scene {group['scene_seed']} | final: {case['event']} | 1x",
                      fill='#536173',font=font(12))
        note=('3D physical replay | exact scientific trajectory match' if view=='three_d' else
              'Top-down x-y projection | green stripe: leading-edge target (not slab-centre target)')
        draw.text((12,height+137),note,fill='#536173',font=font(12));images.append(canvas)
    durations=[int(round((b-a)*1000)) for a,b in zip(times,times[1:])]+[1000]
    images[0].save(path,save_all=True,append_images=images[1:],duration=durations,loop=0,optimize=True,disposal=2)
    with Image.open(path) as gif:
        if gif.n_frames!=len(images):raise RuntimeError('GIF frame count differs')
        actual_duration=sum(gif.seek(i) is None and gif.info.get('duration',0) for i in range(gif.n_frames))
    return dict(file=path.name,frames=len(images),bytes=path.stat().st_size,
                duration_ms=actual_duration,sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root',type=Path,required=True)
    parser.add_argument('--selection',type=Path,required=True)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--select-only',action='store_true')
    parser.add_argument('--only',nargs='*')
    parser.add_argument('--freeze',type=Path)
    parser.add_argument('--width',type=int,default=480);parser.add_argument('--height',type=int,default=360)
    args=parser.parse_args(argv);root=args.project_root.resolve()
    if args.select_only:
        args.selection.parent.mkdir(parents=True,exist_ok=True)
        args.selection.write_text(json.dumps(selection_manifest(root),indent=2)+'\n');return 0
    if args.output is None:parser.error('--output required for rendering')
    manifest=read_json(args.selection);args.output.mkdir(parents=True,exist_ok=True)
    groups=[g for g in manifest['groups'] if args.only is None or g['name'] in args.only]
    if not groups:parser.error('no selected groups')
    for group in groups:
        if args.freeze and not check_freeze(args.freeze)['matches']:raise RuntimeError('source freeze differs')
        end_times=[]
        for case in group['cases']:
            with np.load(root/case['run']/(case['case_id']+'.npz'),allow_pickle=False) as z:end_times.append(float(z['t'][-1]))
        times=display_times(end_times);bounds=viewport(root,group['cases']);records=[];verification=[]
        with tempfile.TemporaryDirectory(prefix='render-',dir=args.output) as temp:
            for side,case in enumerate(group['cases']):
                case_dir=Path(temp)/str(side);case_dir.mkdir()
                frames,report=render_case(root,case,times,bounds,case_dir,args.width,args.height,('#257de0','#ee7c31')[side])
                records.append(frames);verification.append(report)
                print(json.dumps(dict(group=group['name'],**report)),flush=True)
            gifs=[write_gif(group,records,times,view,args.output/(group['name']+'_'+suffix+'.gif'),args.width,args.height)
                  for view,suffix in [('three_d','3d'),('planar','planar')]]
        if args.freeze and not check_freeze(args.freeze)['matches']:raise RuntimeError('source changed while rendering')
        result=dict(group=group,verification=verification,gifs=gifs,
                    source_freeze=args.freeze.name if args.freeze else None,
                    scientific_tolerance='exact row values and trajectory array digests; timing excluded',
                    replay_count=len(group['cases']),representative_only=True)
        (args.output/(group['name']+'_verification.json')).write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(dict(group=group['name'],gifs=gifs)),flush=True)
        del records;gc.collect()
    return 0


if __name__=='__main__':raise SystemExit(main())
