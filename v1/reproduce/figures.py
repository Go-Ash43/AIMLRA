"""Regenerate the measured outcome tables and figures."""
from __future__ import annotations
import csv
import gzip
import json
from pathlib import Path
from typing import Any
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from env.scene import REPO_ROOT, load_env_config
from env.safety import load_coast_parameters
from eval.metrics import summarize
from reproduce.physics import coast_reference


def html_report(out, names):
    from html import escape
    with (out / 'all_metrics.csv').open(newline='') as handle:
        rows = [row for row in csv.DictReader(handle) if row['suite'] != 'sweep']
    fields = ('controller', 'training_seed', 'split', 'episodes', 'successes', 'falls',
              'timeouts', 'placement_error_mean_m', 'mean_compute_ms', 'p95_compute_ms')
    header = '<tr>' + ''.join('<th>' + escape(name) + '</th>' for name in fields) + '</tr>'
    body = ''.join('<tr>' + ''.join('<td>' + escape(row[name]) + '</td>' for name in fields) + '</tr>' for row in rows)
    images = ''.join('<figure><img src="' + escape(name) + '" alt="' + escape(name) + '"><figcaption>' +
                     escape(name.replace('_', ' ').removesuffix('.png')) + '</figcaption></figure>' for name in names)
    text = ('<!doctype html><html lang="en"><meta charset="utf-8"><title>V1 measured results</title>'
        '<style>body{font:16px/1.5 sans-serif;max-width:1300px;margin:32px auto;padding:0 20px}'
        'img{max-width:100%}table{border-collapse:collapse;font-size:12px;display:block;overflow-x:auto}'
        'td,th{border:1px solid #ccc;padding:6px}figure{margin:32px 0}</style>'
        '<h1>V1 measured results</h1><p>1,100 baseline cases and 720 trained-policy cases, with all outcomes retained.</p>'
        '<p>Seeds 12100 and 12101 include repaired training continuations; seed 12102 retains the legacy training path. '
        'Learning curves use recorded completed episodes, excluding parent episodes beyond resume points.</p>'
        '<p>These tables and figures regenerate the archived scientific measurements, including their historical '
        'timing samples. New simulation and policy replays are compared separately; wall-clock equality is not required.</p>'
        '<p><a href="all_metrics.csv">All 62 metric rows</a> · <a href="../verification.json">Reproduction verification</a></p>'
        '<table>' + header + body + '</table>' + images + '</html>')
    (out / 'report.html').write_text(text, encoding='utf-8')


def read_reference(name):
    with gzip.open(REPO_ROOT / 'data/reference' / (name + '.json.gz'), 'rt', encoding='utf-8') as handle:
        return json.load(handle)

def seed_of(table):
    return int(table['suite'].split('_')[-1]) if table['suite'].startswith('trained_seed_') else None


def outcome_plot(out,tables):
    codes=['S0','B1','B2','B6','N1','N2','Oracle','B3','B5','N3']
    fig,axes=plt.subplots(2,2,figsize=(13,8),sharex=True,sharey=True)
    for col,split in enumerate(('eval_id','eval_ood')):
        for row,metric in enumerate(('success_rate','fall_rate')):
            ax=axes[row,col]
            for i,code in enumerate(codes):
                groups=[r for r in tables if r['controller']==code and r['split']==split and r['suite']!='sweep']
                values=np.array([r[metric]*100 for r in groups])
                if not len(values):continue
                mean=values.mean()
                ax.errorbar(i,mean,yerr=np.array([[max(0.,mean-values.min())],[max(0.,values.max()-mean)]]),
                    fmt='o' if code.startswith(('B3','B5','N3')) else 's',color='#246bb2' if len(values)>1 else '#555555',capsize=4)
            ax.set_ylim(-3,103);ax.grid(axis='y',alpha=.2)
            ax.set_ylabel('Success (%)' if row==0 else 'Falls (%)')
            if row==0:ax.set_title('ID: 50 episodes per policy' if split=='eval_id' else 'OOD: 30 episodes per policy')
            ax.set_xticks(range(len(codes)),codes,rotation=35)
    fig.suptitle('Fixed-episode outcomes: PPO mean and range across three policies')
    fig.text(.5,.015,'Grey squares: existing non-RL results; B6 uses 10 cases/split. Blue circles: PPO mean and full seed range, not confidence intervals. Training protocols differ across PPO seeds.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.045,1,.96))
    fig.savefig(out/'trained_comparison.png',dpi=160)
    plt.close(fig)


def training_plot(out,models):
    fig,axes=plt.subplots(2,1,figsize=(11,7),sharex=True)
    for seed,meta in sorted(models.items()):
        history=read_reference('training_history')[seed]
        episodes,repair=history['episodes'],history['repair_boundaries']
        n=min(100,len(episodes))
        x=np.array([e['steps'] for e in episodes])[n-1:]/1e6
        color=None
        for ax,key,label in zip(axes,('r','is_success'),('Episode return','Training success fraction')):
            y=np.convolve([e[key] for e in episodes],np.ones(n)/n,mode='valid')
            line=ax.plot(x,y,label=f'Seed {seed}',color=color)[0]
            color=line.get_color()
            for boundary in repair:ax.axvline(boundary/1e6,color=color,linestyle='--',alpha=.45)
            ax.set_ylabel(label);ax.grid(alpha=.2)
    axes[0].legend(ncol=3)
    axes[1].set_ylim(-.02,1.02);axes[1].set_xlabel('Cumulative training transitions (millions)')
    fig.suptitle('Training curves: moving mean of 100 completed episodes')
    fig.text(.5,.015,'Parent records beyond committed resume points are excluded. Dashed lines mark repaired training continuations. Training success is not held-out performance.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.04,1,.95));fig.savefig(out/'training_curves.png',dpi=160);plt.close(fig)


def safety_plots(out,rows):
    """Show conflicts and saved 40 ms fall attribution including trained PPO."""
    rows=[r for r in rows if r['suite']!='sweep']
    codes=['S0','B1','B2','B6','N1','N2','Oracle','B3','B5','N3']
    heights=sorted({r['cabinet_height'] for r in rows})
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    for ax,key,title in zip(axes,('object_conflicts','arm_conflicts'),('Object QP slack','Arm QP slack')):
        for j,code in enumerate(codes):
            values=[]
            for height in heights:
                group=[r for r in rows if r['controller']==code and r['cabinet_height']==height]
                controls=sum(r['steps'] for r in group)
                values.append(1000*sum(r.get(key,0) for r in group)/controls if controls else 0)
            ax.bar(np.arange(len(heights))+(j-4.5)*.08,values,.075,label=code)
        ax.set(xticks=np.arange(len(heights)),xticklabels=[f'{h:g}' for h in heights],
            xlabel='Cabinet height (m)',ylabel='Conflicts per 1,000 controls',title=title)
        if not any(r.get(key,0) for r in rows):ax.text(.5,.5,'0 recorded conflicts',transform=ax.transAxes,ha='center')
        ax.set_ylim(bottom=0)
    axes[1].legend(fontsize=8,ncol=2)
    fig.text(.5,.015,'Main ID/OOD and B6 subset only. PPO controls aggregate all three policies on repeated scenes; this is descriptive exposure, not independent replication.',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.06,1,1));fig.savefig(out/'conflicts_by_height.png',dpi=160);plt.close(fig)
    falls=[r for r in rows if r['fell']]
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    bottom=np.zeros(len(codes))
    for value,label in ((True,'Touching at last reference-safe step'),(False,'Separated at last reference-safe step'),(None,'No logged safe step / unavailable')):
        values=[sum(r['controller']==code and (r.get('fall_attribution') or {}).get('last_coast_safe_contact_true') is value for r in falls) for code in codes]
        axes[0].bar(codes,values,bottom=bottom,label=label);bottom+=values
    axes[0].set(ylabel='Falls',title=f'{len(falls)} main/subset falls, including all PPO policies')
    axes[0].tick_params(axis='x',rotation=35);axes[0].legend(fontsize=7)
    finite=[r['fall_attribution']['intervention_to_release_seconds'] for r in falls
        if (r.get('fall_attribution') or {}).get('intervention_to_release_seconds') is not None]
    bins=np.histogram_bin_edges(finite,bins=min(15,max(3,len(finite)))) if finite else 3
    for learned,label in ((False,'Non-RL'),(True,'PPO, all policies')):
        values=[r['fall_attribution']['intervention_to_release_seconds'] for r in falls
            if r['suite'].startswith('trained_seed_')==learned and (r.get('fall_attribution') or {}).get('intervention_to_release_seconds') is not None]
        if values:axes[1].hist(values,bins=bins,alpha=.6,label=label)
    axes[1].set(xlabel='Final logged separation minus first intervention (s)',ylabel='Falls',
        title=f'Available {len(finite)}/{len(falls)}; unavailable {len(falls)-len(finite)}')
    axes[1].legend(fontsize=8)
    fig.text(.5,.015,'40 ms logs. Reference safety is counterfactual for ordinary baselines; a safe logged scalar does not certify contact authority or continuous-state safety.',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.06,1,1));fig.savefig(out/'fall_attribution.png',dpi=160);plt.close(fig)


def write_tables(out,tables):
    enriched=[{**r,'training_seed':seed_of(r)} for r in tables]
    with (out/'all_metrics.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(enriched[0]));w.writeheader();w.writerows(enriched)
    main=[r for r in enriched if r['suite']!='sweep']
    lines=['| Controller | Training seed | Split | Episodes | Success | Falls | Timeouts | Error mm | Success time s | Interventions | Object / arm conflicts | Mean / p95 ms |',
           '|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---|']
    fmt=lambda x,scale=1:'—' if x is None else f'{x*scale:.2f}'
    for r in main:
        lines.append(f"| {r['controller']} | {r['training_seed'] or '—'} | {r['split']} | {r['episodes']} | {r['successes']} | {r['falls']} | {r['timeouts']} | {fmt(r['placement_error_mean_m'],1000)} | {fmt(r['time_to_success_mean_s'])} | {r['interventions']} | {r['object_conflicts']} / {r['arm_conflicts']} | {fmt(r['mean_compute_ms'])} / {fmt(r['p95_compute_ms'])} |")
    (out/'main_table.md').write_text('\n'.join(lines)+'\n')
    fig,ax=plt.subplots(figsize=(15,13));ax.axis('off')
    cells=[[r['controller'],r['training_seed'] or '—',r['split'].replace('eval_',''),
        f"{r['successes']}/{r['episodes']}",str(r['falls']),str(r['timeouts']),
        fmt(r['placement_error_mean_m'],1000),f"{fmt(r['mean_compute_ms'])} / {fmt(r['p95_compute_ms'])}"] for r in main]
    table=ax.table(cellText=cells,colLabels=['Controller','Seed','Split','Success','Falls','Timeouts','Error mm','Compute mean/p95 ms'],loc='center',cellLoc='center')
    table.auto_set_font_size(False);table.set_fontsize(10);table.scale(1,1.5)
    for (row,col),cell in table.get_celld().items():
        cell.set_edgecolor('#d0d5da')
        if row==0:cell.set_facecolor('#e8edf3')
    ax.set_title('Measured comparison: all trained seeds retained',pad=15)
    fig.text(.5,.025,'B6 is a declared subset; PPO rows use the same 50 ID/30 OOD cases per policy. Errors cover recorded endpoints. Compute was collected under different host/load conditions.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.04,1,.98));fig.savefig(out/'main_table.png',dpi=160);plt.close(fig)
    return main


def save(fig,out,name):
    fig.savefig(out/name,dpi=150,bbox_inches='tight')
    plt.close(fig)


def friction_figure(out,rows):
    fig,axes = plt.subplots(1,2,figsize=(13,5),layout='constrained')
    ax = axes[0]
    tables = summarize(rows)
    for code in ('B1','B2','B6','N1','N2','Oracle'):
        group = sorted((r for r in tables if r['suite']=='sweep' and r['controller']==code),key=lambda r:r['friction_ratio'])
        x,y = [r['friction_ratio'] for r in group],[r['fall_rate'] for r in group]
        low = [r['fall_rate']-r['fall_rate_ci95'][0] for r in group]
        high = [r['fall_rate_ci95'][1]-r['fall_rate'] for r in group]
        ax.errorbar(x,y,yerr=[low,high],marker='o',capsize=3,label=code,alpha=.8)
        axes[1].plot(x,[r['success_rate'] for r in group],marker='o',label=code,alpha=.8)
    ax.set(xlabel='Planner assumed effective friction / true calibrated friction',ylabel='Fall rate (Wilson 95% intervals)',
        title='Fixed paired ID cohort: 20 episodes per ratio and variant',ylim=(-.025,1.025))
    ax.set_xticks([.5,.75,1,1.5,2])
    ax.legend(ncol=3)
    axes[1].set(xlabel='Same friction ratio',ylabel='Success fraction',ylim=(-.025,1.025),
        title='Task success alongside falls; all20outcomes retained')
    axes[1].set_xticks([.5,.75,1,1.5,2])
    axes[1].legend(ncol=3)
    fig.text(.5,-.025,'Ratio setup is privileged experimental input. N2 keeps its causal prior/posterior; Oracle filter keeps true friction.',ha='center',fontsize=8)
    save(fig,out,'friction_ratio.png')


def release_figure(out,path,summary,case_id):
    row = next(r for r in summary['cases'] if r['case_id']==case_id)
    with np.load(path/'annotated_release.npz',allow_pickle=False) as a:
        t = a['t']-row['command']['time']
        env = load_env_config()
        protocol = {'candidate':json.loads((REPO_ROOT/'data/calibration/rotation_envelope.json').read_text())['parameters']}
        p = load_coast_parameters(env)
        d = env['counter']['x_max']-a['origin'][:,0]-env['params']['limits']['com_offset_abs']*(abs(np.cos(a['yaw']))+abs(np.sin(a['yaw'])))
        # This is the explicitly privileged laboratory instrument, not public sensing.
        if not row['lag']:
            from dataclasses import replace
            p = replace(p,tau_eff=0.)
        v = a['origin_velocity'][:,:2]
        mu = row['command']['mu_hat']
        old = coast_reference(d,v,mu,env['safety']['delta'],p)
        new = coast_reference(d,v,mu,env['safety']['delta'],p,protocol['candidate'])
        fig,axes = plt.subplots(3,1,figsize=(10,8),sharex=True,layout='constrained')
        axes[0].plot(t,np.linalg.norm(a['tip_velocity'][:,:2],axis=1),label='Measured fingertip speed')
        axes[0].plot(t,np.linalg.norm(v,axis=1),label='Measured slab origin speed')
        axes[0].axhline(row['speed'],ls=':',color='grey',label='Commanded target speed')
        axes[0].set_ylabel('Speed (m/s)')
        axes[1].plot(t,d-env['safety']['delta'],label='Instrument h_dist')
        axes[1].plot(t,old,label='Original instrument h_coast')
        axes[1].plot(t,new,label='Adopted instrument h_coast')
        axes[1].axhline(0,color='grey',lw=.6)
        axes[1].set_ylabel('Barrier (m)')
        axes[2].step(t,a['finger_contact'].astype(int),where='post',label='Actual fingertip contact')
        axes[2].set(xlabel='Seconds relative to release command',ylabel='Contact',ylim=(-.1,1.1))
        for ax in axes:
            ax.axvline(0,color='black',ls='--',label='Release command')
            ax.axvline(row['release_time']-row['command']['time'],color='purple',ls=':',label='Final mechanical separation')
            ax.legend(fontsize=7,loc='upper right')
            ax.set_xlim(-.35,min(t[-1],.7))
        fig.suptitle(f"{case_id}: lag {'ON' if row['lag'] else 'OFF'}; target {row['speed']:.3f}, measured release {row['release_speed']:.3f} m/s")
        save(fig,out,'annotated_release.png')


def overshoot_figure(out,summary):
    fig,axes = plt.subplots(2,2,figsize=(11,9),layout='constrained')
    for col,lag in enumerate((True,False)):
        for ratio in (.5,1,1.5,2):
            rows = [r for r in summary['cases'] if r['group']=='boundary' and r['lag']==lag and r['ratio']==ratio]
            for j,key in enumerate(('predicted_overshoot','delta_ref')):
                axes[j,col].scatter([r['command'][key]*1000 for r in rows],[r['measured_overshoot']*1000 for r in rows],s=22,label=f'ratio {ratio:g}')
        for j in range(2):
            ax = axes[j,col]
            low = min(*ax.get_xlim(),*ax.get_ylim())
            high = max(*ax.get_xlim(),*ax.get_ylim())
            ax.plot([low,high],[low,high],'k--',lw=.7)
            ax.axhline(0,color='grey',lw=.5)
            ax.set(title='Lag '+('ON' if lag else 'OFF'),ylabel='Measured signed overshoot (mm)',
                xlabel=('Prospective forecast' if j==0 else 'Raw Delta_ref')+' (mm)')
            ax.legend(fontsize=8)
    fig.suptitle('128 controlled boundary releases: raw Delta and complete forecast are distinguished')
    save(fig,out,'overshoot.png')


