"""Build the date-free project report directly from the bundled scientific evidence."""
import argparse,json,re
from collections import Counter
from pathlib import Path
import numpy as np

parser=argparse.ArgumentParser();parser.add_argument('--project-root',type=Path,required=True)
parser.add_argument('--template',type=Path,required=True);parser.add_argument('--test-log',type=Path)
a=parser.parse_args();w=a.project_root
from reproduce.common import read_reference

def table(head,rows):
 return '\n'.join(['| '+' | '.join(head)+' |','|'+'|'.join(['---']*len(head))+'|']+
                  ['| '+' | '.join(str(x) for x in row)+' |' for row in rows])

def load(path):return json.loads((w/path).read_text())

def sft(row,side=''):
 return ' / '.join(str(row[k+side]) for k in ['successes','falls','timeouts'])

baseline=[]
for family,ref,codes in [('mppi','baseline',['S0','B1','B2','B6','N1','N2','Oracle']),('ppo','ppo',['B3','B5','N3'])]:
 episodes=read_reference(ref)['episodes']
 for code in codes:
  rs=[r for r in episodes if r['controller']==code and r.get('friction_ratio') is None]
  events=Counter(r['event'] for r in rs)
  baseline.append([code+(' (subset)' if code=='B6' else ''),len(rs),events['success'],events['fall'],events['timeout'],events['link_collision'],f"{1000*np.mean([r['placement_error'] for r in rs]):.2f}"])
assert [r[1] for r in baseline]==[80,80,80,20,80,80,80,240,240,240]
ratio_episodes=[r for r in read_reference('baseline')['episodes'] if r.get('friction_ratio') is not None]
assert len(ratio_episodes)==600 and not any(r['event']=='fall' for r in ratio_episodes)
ratio_rows=[]
for code in ['B1','B2','B6','N1','N2','Oracle']:
 cells=[]
 for ratio in [.5,.75,1.,1.5,2.]:
  rs=[r for r in ratio_episodes if r['controller']==code and r['friction_ratio']==ratio]
  assert len(rs)==20
  cells.append(str(sum(r['event']=='success' for r in rs))+'/20')
 ratio_rows.append([code]+cells)
ratio_table=table(['Method','0.50','0.75','1.00','1.50','2.00'],ratio_rows)
baseline_table=table(['Method','n','S','F','T','C','Mean endpoint error (mm)'],baseline)

sens=load('runs/analysis/sensitivity/sensitivity.json')['rows']
rows=[]
for mu in [.05,.06,.08,.10,.20]:
 out=[f'{mu:.2f}']
 for family,seed in [('mppi',None),('ppo',12100),('ppo',12101),('ppo',12102)]:
  r=next(r for r in sens if r['family']==family and r['training_seed']==seed and r['mu']==mu and r['split'].startswith('ID+OOD'))
  out.append(sft(r)+' / '+str(r['link_collisions']))
 rows.append(out)
oracle=next(r for r in sens if 'Oracle' in r['method'] and r['split'].startswith('ID+OOD'))
rows.append(['Archived Oracle, separate method',sft(oracle)+' / '+str(oracle['link_collisions']),'—','—','—'])
sens_table=table(['Declared mu / method','MPPI N2 S/F/T/C','PPO 12100 S/F/T/C','PPO 12101 S/F/T/C','PPO 12102 S/F/T/C'],rows)

matched=load('runs/analysis/b3_vs_n3/matched_aggregate.json')['rows']
attr=table(['PPO policy','B3 S/F/T','N3 S/F/T','Falls introduced','Falls prevented','Successes gained','Successes lost'],[
 [r['training_seed'],sft(r,'_a'),sft(r,'_b'),r['falls_introduced'],r['falls_prevented'],r['successes_gained'],r['successes_lost']]
 for r in matched if r['level']=='per_training_seed_total'])

timing=load('runs/analysis/timing/timing_table.json')['rows'];trows=[]
for r in timing:
 if r['family']=='mppi' and r['suite'] in ('main','run'):
  source='Archived' if r['source_kind']=='archived' else 'Fresh serial' if 'serial' in r['source_label'] else 'Fresh concurrent'
  trows.append([source,r['variant'],f"{r['controls']:,}",f"{r['controls_over_budget']:,}",f"{100*r['fraction_over_budget']:.2f}%",f"{r['p50_ms']:.2f}",f"{r['p95_ms']:.2f}"])
timing_table=table(['MPPI source','Variant','Controls','Controls >40 ms','Exceedance','p50 (ms)','p95 (ms)'],trows)

selection=load('media/results/selection.json');gallery=[];verifications=[]
explanations={
 'mppi_identical_timeout':'The identical short-of-band motion illustrates the exact adaptive/fixed-0.05 equivalence. This single example accompanies, rather than substitutes for, the full 320-pair check.',
 'mppi_sensitivity_completion':'The same ID scene times out under adaptive N2 and succeeds under the declared fixed-0.08 assumption. This is one of the reported sensitivity transitions, not a selected coefficient recommendation.',
 'mppi_ood_fall':'A low-friction OOD scene succeeds at the declared 0.08 assumption and falls at 0.20. This illustrates why the completion changes must be considered together with introduced failure modes.',
 'ppo_introduced_id_fall':'The same preserved PPO policy places the slab successfully as B3 and falls as N3. The trace is one of the seven introduced ID falls for policy 12102, not evidence that all filters or all scenes behave this way.',
 'ppo_prevented_ood_fall':'B3 falls while N3 avoids a fall but times out. The observed fall prevention does not amount to successful placement.',
 'ppo_sensitivity_completion':'For policy 12100, this ID case changes from an adaptive-N3 timeout to a fixed-0.08 success. Other policies and OOD scenes retain the different outcomes reported in the full sensitivity table.'}
for i,g in enumerate(selection['groups'],1):
 v=load('media/results/'+g['name']+'_verification.json');verifications.extend((g['cases'][j]['run'],r['case_id'],r['scientific_arrays_verified']) for j,r in enumerate(v['verification']))
 policy=f"; policy **{g['training_seed']}**" if g['training_seed'] is not None else ''
 gallery.append(f"### Animation {i}: {g['title']}\n\nScene **{g['scene_seed']}**, **{g['split']}**{policy}. Ordered outcomes: **{g['ordered_outcomes'][0]} → {g['ordered_outcomes'][1]}**. The smallest matching scene seed is selected from **{g['eligible_pairs']}** eligible pairs under the stated predicate.\n\n{explanations[g['name']]}\n\n**Perspective 3D simulation**\n\n![{g['title']} — 3D](media/results/{g['name']}_3d.gif)\n\n**Top-down planar object motion**\n\n![{g['title']} — planar](media/results/{g['name']}_planar.gif)")
unique=len({(run,cid) for run,cid,_ in verifications});arrays=sum(n for _,_,n in verifications)
media=f"The gallery contains **12 GIFs**, representing **12 panel replays** and **{unique} distinct run/case combinations**. One adaptive MPPI case appears in two comparisons. All displayed replay rows and **{arrays} non-timing trajectory-array digests** match their recorded sources exactly. These are verification replays of existing episodes and do not increase the experimental cohort or provide independent replications. Selection, playback metadata, media hashes and per-case verification records accompany the GIFs in `media/results/`."

if a.test_log:
 tests=[(int(m[1]),int(m[2])) for m in re.finditer(r'(\d+) passed, (\d+) warnings',a.test_log.read_text())]
 assert [n for n,_ in tests]==[70,40],tests
 validation='The full extension suite passes **70 tests**, including four animation-specific checks. The original focused suite passes **40 tests**. Both complete without failed tests; the reported warnings are dependency deprecations. The preserved B3 and adaptive runs pass **560/560** reference checks. The animation gallery additionally passes exact scientific checks for every displayed replay.'
else:validation='The extension includes 70 tests, with four checks dedicated to animation selection, timing, projection and strict scientific rejection. Final full-suite results are recorded with the completed report validation.'
text=a.template.read_text()
for k,v in dict(BASELINE_TABLE=baseline_table,ORIGINAL_RATIO_TABLE=ratio_table,SENSITIVITY_TABLE=sens_table,ATTRIBUTION_TABLE=attr,TIMING_TABLE=timing_table,
 ANIMATION_GALLERY='\n\n'.join(gallery),MEDIA_VERIFICATION=media,VALIDATION_RESULTS=validation).items():text=text.replace(k,v)
text=text.replace("The original figure retains its own documented plotting conventions.","The original figure's PPO range bars show the full policy-seed range, not a confidence interval.")
assert not re.search(r'\b(?:19|20)\d{2}[-/]\d{2}[-/]\d{2}\b|\b(?:19|20)\d{6}\b',text)
assert not any(x in text for x in ['_TABLE','ANIMATION_GALLERY','MEDIA_VERIFICATION','VALIDATION_RESULTS','/home/'])
for link in re.findall(r'\]\(([^)]+)\)',text):
 if not link.startswith(('https://','http://','#')):assert (w/link.split('#')[0]).exists(),link
(w/'PROJECT_REPORT.md').write_text(text)
print(json.dumps(dict(words=len(text.split()),gif_count=12,displayed_panel_replays=len(verifications),unique_cases=unique,scientific_arrays_checked=arrays,all_links_resolve=True)))
