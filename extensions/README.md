# Edge-slide v1 research extension

This extension imports the unchanged v1 project through `EDGE_SLIDE_V1`. It does not contain v1 assets, checkpoints, references or training code. The experiments reuse the frozen scenes, policy checkpoints, episode runners, estimator thresholds and original controller settings. The additional fixed-mu values are a declared sensitivity analysis, with no tuning or method selection.

## Contents and dependencies

`edgeslide_ext/` contains the runner, fixed-friction wrapper, diagnostic instrumentation, exact comparison, matched accounting, timing analysis, geometric calculation, fall-attribution evidence and figure generation. `tests/` contains the extension tests. `results/` contains selected tables, figures and their selection metadata, without raw trajectories or logs.

The parent workspace retains `runs/` (raw results and analysis), `runs/freeze/` (the source-hash freeze manifests used by each batch), `logs/`, `audit/`, `working/` (host environment and launch scripts), and `cache/`. These directories are intentionally separate from this clean extension.

The unchanged v1 tree must supply its assets, calibration files, frozen scene manifests, checkpoints, and archived reference data. Set `EDGE_SLIDE_V1` to that tree before importing this package; `_v1path.py` validates it. The recorded environment uses Python 3.11, NumPy 1.26.4, MuJoCo 3.3.2, Torch 2.6.0+cpu, stable-baselines3 2.6.0, SciPy 1.15.3, PyYAML 6.0.2, pytest 8.3.5, and Matplotlib. No packages were installed for the extension.

## Reproduction

Use new output directories: the experiment runner and exact comparison refuse to overwrite results. Always run outside v1, disable bytecode writes, and keep cache directories outside v1. On this workspace, start at the parent of `extensions/`:

```bash
source working/env.sh
cd "$W/working"
```

The host-local helper sets `$PY`, `$W`, `$EDGE_SLIDE_V1`, `PYTHONPATH="$W/extensions:$EDGE_SLIDE_V1"`, `PYTHONDONTWRITEBYTECODE=1`, workspace-local caches and BLAS/OpenMP threads to one. For a relocated package, configure these same variables for the new workspace and unchanged v1 installation. No reusable extension module embeds a machine path.

Run tests and audit:

```bash
"$PY" -m pytest -p no:cacheprovider --rootdir="$W/extensions" \
  -c "$W/extensions/pytest.ini" --basetemp="$W/cache/pytest/repro_ext" -q "$W/extensions/tests"
"$PY" -m pytest -c "$W/working/pytest_original.ini" --rootdir="$W/working" \
  --basetemp="$W/cache/pytest/repro_orig" -q \
  "$EDGE_SLIDE_V1"/tests/test_{friction_estimator,mppi,eval_harness,run_contracts,trained_ppo_evaluation}.py
./verify_preservation.sh repro
find "$W/extensions" -name __pycache__
```

The original main batch used freeze `ext_v1_main`; the declared sensitivity used `ext_v2_sweep`. Final documentation is written after compute, so the final README is intentionally absent from the compute freeze. An exact source archive for the completed sensitivity batch is retained as `runs/freeze/ext_v2_sweep_source.tar.gz`. After compute, figure-only changes added collision display and corrected the introduced-fall plot count; they do not change controllers or estimation. Retain each batch's own protocol and freeze; do not rewrite old freezes to match later documentation.

To reproduce the main 640 episodes with the current extension, make a new freeze and run each family/variant into a new directory. These commands are serial across batches and remain below the 16-thread limit:

```bash
"$PY" -m edgeslide_ext.freeze --output "$W/runs/freeze/repro_main.json" --label repro_main
for family in mppi ppo; do
  for variant in adaptive fixed005; do
    "$PY" -m edgeslide_ext.ablation --family "$family" --variant "$variant" \
      --workers 2 --diagnostics --freeze "$W/runs/freeze/repro_main.json" \
      --output "$W/runs/repro_main/${family}_${variant}"
  done
done
```

To reproduce the sensitivity, use a new freeze and the same predeclared manifests (80 MPPI and 240 PPO cells at each setting). The original central launch was `./launch_sweep.sh ext_v2_sweep`; the following portable loop is serial across batches:

```bash
"$PY" -m edgeslide_ext.freeze --output "$W/runs/freeze/repro_sweep.json" --label repro_sweep
for family in mppi ppo; do
  for mu in 0.06 0.08 0.10 0.20; do
    "$PY" -m edgeslide_ext.ablation --family "$family" --variant fixedmu --fixed-mu "$mu" \
      --workers 2 --freeze "$W/runs/freeze/repro_sweep.json" \
      --output "$W/runs/repro_sweep/${family}_mu${mu}"
  done
done
```

Do not edit `extensions/` during a frozen batch. MPPI uses four rollout threads per worker; the original sensitivity launch used two simultaneous batches with two workers each (16 compute threads). PPO used 4+4+3+3 single-threaded workers. No cloud compute was used.

The following commands reproduce analyses of the recorded runs (use new analysis output names if rerunning):

```bash
for family in mppi ppo; do
  "$PY" -m edgeslide_ext.compare validate --family "$family" \
    --run "$W/runs/main/${family}_adaptive" --output "$W/runs/analysis/repro_validate_${family}.json"
  "$PY" -m edgeslide_ext.compare variants --adaptive "$W/runs/main/${family}_adaptive" \
    --fixed "$W/runs/main/${family}_fixed005" --output "$W/runs/analysis/repro_variants_${family}"
  for tag in 0p060 0p080 0p100 0p200; do
    "$PY" -m edgeslide_ext.compare variants --adaptive "$W/runs/main/${family}_adaptive" \
      --fixed "$W/runs/sweep/${family}_mu${tag}" --output "$W/runs/analysis/repro_compare_${family}_${tag}"
  done
done
"$PY" -m edgeslide_ext.matched --adaptive "$W/runs/main/mppi_adaptive" \
  --fixed "$W/runs/main/mppi_fixed005" --adaptive "$W/runs/main/ppo_adaptive" \
  --fixed "$W/runs/main/ppo_fixed005" --reference auto --output "$W/runs/analysis/repro_matched"
"$PY" -m edgeslide_ext.diag_analysis --runs "$W/runs/main/"{mppi,ppo}_{adaptive,fixed005} \
  --output "$W/runs/analysis/repro_diagnostics"
args=()
for family in mppi ppo; do
  args+=(--run "$W/runs/main/${family}_adaptive" --run "$W/runs/main/${family}_fixed005")
  for tag in 0p060 0p080 0p100 0p200; do
    args+=(--run "$W/runs/sweep/${family}_mu${tag}")
  done
done
"$PY" -m edgeslide_ext.matched sensitivity "${args[@]}" --oracle --output "$W/runs/analysis/repro_sensitivity"
"$PY" -m edgeslide_ext.matched --a "$W/runs/b3/ppo_B3" --b "$W/runs/main/ppo_adaptive" \
  --a-label B3 --b-label N3 --output "$W/runs/analysis/repro_b3_vs_n3"
"$PY" -m edgeslide_ext.attribution --a "$W/runs/b3/ppo_B3" --b "$W/runs/main/ppo_adaptive" \
  --a-label B3 --b-label N3 --validate-a ppo --output "$W/runs/analysis/repro_attribution"
"$PY" -m edgeslide_ext.bound_geometry --runs "$W/runs/main/mppi_adaptive" "$W/runs/main/ppo_adaptive" \
  --output "$W/runs/analysis/repro_geometry"
"$PY" -m edgeslide_ext.figures --matched "$W/runs/analysis/repro_matched" \
  --timing "$W/runs/analysis/timing" --sensitivity "$W/runs/analysis/repro_sensitivity" \
  --output "$W/runs/analysis/repro_figures"
```

To reproduce the timing table from the recorded cohorts:

```bash
args=()
for family in mppi ppo; do
  if [ "$family" = mppi ]; then
    main_label='fresh-local-main-concurrent(2 MPPI batches x2 workers x4 threads; diagnostics on)'
    serial_label='fresh-local-serial(1 worker x4 threads; no diagnostics)'
  else
    main_label='fresh-local-main-concurrent(2 PPO batches x7 workers; diagnostics on)'
    serial_label='fresh-local-serial(1 worker; no diagnostics)'
  fi
  args+=(--run "$W/runs/main/${family}_adaptive" --label "$main_label")
  args+=(--run "$W/runs/main/${family}_fixed005" --label "$main_label/fixed")
  args+=(--run "$W/runs/timing/${family}_adaptive" --label "$serial_label")
  args+=(--run "$W/runs/timing/${family}_fixed005" --label "$serial_label/fixed")
done
"$PY" -m edgeslide_ext.timing "${args[@]}" --archived baseline --archived ppo \
  --output "$W/runs/analysis/repro_timing"
```

To rerun the serial compute cohort, select scene seeds 3000–3009 and 4000–4009 with `ablation --seeds`, all PPO policies, `--workers 1`, and diagnostics omitted; run one batch at a time under a new freeze and new output paths. The original command pattern is retained in `working/launch_timing.sh`. To rerun B3 with the unchanged original evaluator:

```bash
"$PY" -m eval.trained_ppo --policy-index "$EDGE_SLIDE_V1/policies/index.json" \
  --controller B3 --workers 7 --output "$W/runs/repro_b3/ppo_B3"
```

The workspace export command is `"$PY" select_results.py --workspace "$W"` from `working/`, after analyses exist and with empty `runs/analysis/publication/` and `extensions/results/`. It builds portable table exports, verifies complete coverage, then copies the selected files. `results/selection.json` records sources, transformations, selection rules and SHA-256 hashes for all selected artifacts.

## Cohorts, validation and comparison rules

The fresh runs cover **2,320 episode-runs**: main ablation 640 (80 MPPI + 240 PPO cells per variant), sensitivity 1,280 (80 + 240 at each of four declared mu values), serial timing 160 (20 MPPI + 60 PPO cells per variant), and B3 240. Every declared case is present; there are zero execution errors and zero missing trajectories. These are repeated policy-scene evaluations, not 2,320 independent scenes. Each full method uses 50 ID and 30 OOD scenes; PPO uses policies 12100, 12101 and 12102 on those same scenes.

Fresh adaptive N2/N3 match the archived reference in 80/80 and 240/240 cases; fresh B3 matches in 240/240. All non-timing reference trajectory digests and episode scientific fields pass. Each of the eight sensitivity comparisons contains its full 80 or 240 matched pairs, and all report unchanged v1 source digests. See `results/coverage.csv`, `results/reference_validation.csv`, `results/sweep_comparison_summary.csv` and `results/sweep_first_divergence.csv`.

Reference checks use the preserved v1 `differences` and `array_digest` rules; timing is excluded. Variant trajectory comparisons use exact elementwise equality (`atol=rtol=0`, NaNs equal) and disclose the partition: `mu_post_std` and `friction_segments` are estimator bookkeeping expected to differ; `controller_id` and `episode_id` are identifiers; `mu_hat`, `h_coast`, `controller_h_coast`, `filter_h_before`, `filter_bound` and `constraint_bound` are filter-derived fields; every other non-timing field is in the physical/action/event group. Timing fields are excluded, never claimed equal. Rows use the original comparison rules and disclose ignored provenance fields. No estimator threshold was relaxed.

The main runs were frozen before sensitivity support and final analysis code were added. The source/config/checkpoint digest is unchanged across these runs; extension digests differ as disclosed in the comparison reports. This is expected version provenance, not identical extension source across all batches.

Matched accounting joins `(family, split, scene seed, training seed)` and includes every declared cell. Missing and execution-error cases stay in denominators. Gained/lost successes and prevented/introduced falls are directional transitions from a to b. Both flags can apply to one pair (e.g. success to fall). Placement errors include recorded failure endpoints with their counts disclosed; rates per 1,000 controls use summed events divided by summed controls. PPO policies share the same scenes. Per-policy rows are primary; pooled rows are descriptive only. There are no pooled confidence intervals, bootstrap intervals, significance tests or claims of independent PPO-seed replicates.

## Findings

The adaptive and fixed-0.05 runs are physically identical in all 320 matched pairs, including actions, states and outcomes. MPPI N2 has 15 successes, 0 falls and 65 timeouts among 80 scenes; PPO N3 has 54 successes, 11 falls and 175 timeouts among 240 policy-scene cells. There are zero gained/lost successes or prevented/introduced falls. Only estimator bookkeeping differs: posterior standard deviation in all pairs and accepted-segment counts in 1/80 N2 and 15/240 N3 episodes. This cohort therefore does not show an outcome benefit from online estimation over a fixed effective mu of 0.05.

`mu_hat` remains 0.05 throughout all 320 adaptive episodes. Of 8,755 rejected segments, 8,748 are rejected for insufficient duration or sample count. Offline replay of the unchanged estimator agrees with the live diagnostic records in 320/320 adaptive cases. Fixed-run replay is a counterfactual diagnostic; the fixed controller's estimator was disabled. End-of-episode trailing-segment checks operate on a deep copy and never feed the controller.

The sensitivity results depend on both mu and policy; they do not show a monotone improvement in safety or task performance. Counts below are **success / fall / timeout / link collision**, over 80 ID+OOD cells per column. PPO columns remain separate policies on shared scenes. The adaptive counts equal the fixed-0.05 row exactly.

| Declared fixed mu or method | MPPI N2 | PPO 12100 | PPO 12101 | PPO 12102 |
|---|---:|---:|---:|---:|
| 0.05 | 15 / 0 / 65 / 0 | 42 / 1 / 37 / 0 | 12 / 0 / 68 / 0 | 0 / 10 / 70 / 0 |
| 0.06 | 47 / 0 / 33 / 0 | 57 / 1 / 22 / 0 | 17 / 0 / 63 / 0 | 0 / 6 / 74 / 0 |
| 0.08 | 78 / 0 / 2 / 0 | 74 / 0 / 6 / 0 | 13 / 0 / 67 / 0 | 5 / 1 / 74 / 0 |
| 0.10 | 76 / 1 / 3 / 0 | 71 / 0 / 9 / 0 | 13 / 1 / 66 / 0 | 11 / 2 / 67 / 0 |
| 0.20 | 53 / 8 / 17 / 2 | 61 / 4 / 15 / 0 | 33 / 6 / 41 / 0 | 21 / 6 / 53 / 0 |
| Archived Oracle (separate privileged method) | 75 / 0 / 5 / 0 | — | — | — |

Every setting is retained, without selecting a preferred mu. Exact comparisons against the adaptive runs report outcome changes in 36, 63, 64 and 54 MPPI pairs and 48, 60, 77 and 112 PPO pairs for mu=0.06, 0.08, 0.10 and 0.20 respectively. Net counts conceal gained/lost successes and both introduced/prevented falls; full transitions are retained in the comparison reports. `results/sensitivity.csv` also separates ID/OOD and includes placement errors and exposure rates. Oracle uses privileged true mapped friction, so its row is descriptive context for a different method.

The geometric calculation places the positive-push threshold at 29.58 mm leading-edge overhang for mu=0.05 and yaw=0, below the placement band's 30 mm lower edge. The required conservative clearance is 30.42 mm, combining delta 5 mm, k-epsilon 0.435 mm, rotation allowance 8.65 mm and K-b 16.34 mm. The local bound slope is about 1.58/s (time constant about 0.63 s). This is a static property of the adopted bound. It omits lateral motion, coasting after release, slack and perception error. N2 and PPO policy 12100 timeouts tend to finish near but below that threshold at small yaw; successful endpoints tend to have larger yaw. Policies 12101/12102 often stop much farther below it, with separation or proposals that do not advance. These are observed patterns rather than causal proof of timeout mechanisms.

Matched B3-to-N3 results show different tradeoffs across policies. Counts are success / fall / timeout on the same 80 scenes per policy:

| PPO policy | B3 | N3 | Falls introduced / prevented |
|---|---:|---:|---:|
| 12100 | 52 / 4 / 24 | 42 / 1 / 37 | 1 / 4 |
| 12101 | 33 / 6 / 41 | 12 / 0 / 68 | 0 / 6 |
| 12102 | 49 / 10 / 21 | 0 / 10 / 70 | 9 / 9 |

As a descriptive count across dependent policies, N3 introduces 8/150 ID falls (all were B3 successes), with seven in policy 12102 and one in 12100. It also introduces two OOD falls, both in 12102, while preventing 19 of the 20 B3 OOD falls; one OOD fall is shared. Across ID+OOD, nine introduced falls were B3 successes and one was a B3 timeout. All 240 pairs remain in `b3_vs_n3_all_pairs.csv`; 133 outcome-changing pairs have detailed evidence, including 29 fall-change pairs (10 introduced and 19 prevented).

For all ten introduced-fall pairs, the first applied-command difference and N3 filter modification occur at 0.12–0.16 s control-record times; first recorded state differences occur in those same control records. The final N3 coast-safe record has `contact_true=False` in all ten. This highlights the distinction between a logged controller barrier value and physical contact; it does not identify the cause of the falls. The trace figures show every introduced fall, grouped by policy. Full event sequences, release timing, contact-guard/status history, endpoints and overlapping success/fall flags are retained in `outcome_transition_evidence.csv`.

Archived N2 timing has 95.6% of controls exceeding 40 ms, with p50/p95 about 51.7/64.7 ms. Fresh concurrent N2 main runs have about 94.0% (adaptive) / 95.3% (fixed) over budget; serial timing falls to about 2.4% / 1.5%, with adaptive p50/p95 about 27.1/35.0 ms. Planning contributes about 96% of concurrent N2 controller compute. N3 is much faster in these records; the concurrent fixed run includes one approximately 94 ms control. See the per-source and per-policy timing table for counts, percentiles and exceptions.

The timing sources are deliberately separate: archived host/configuration unknown, fresh main concurrent with diagnostics, and fresh serial without diagnostics. The serial cohort is the first 10 ID plus first 10 OOD scenes by seed, using all three PPO policies. Single-threaded coordinator post-processing overlapped the first minutes of serial adaptive MPPI. Timing is controller compute only (planning/inference + filter + arm QP), excluding reset, physics, sensing and communication. Budget exceedance means strictly greater than 40 ms; percentiles are NumPy linear percentiles over individual controls. These are offline host/load measurements, not evidence of real-time hardware capability. Faster computation does not imply better simulated safety.

## Selection rules and limitations

All declared mu values are reported, with no choice of a best setting. Oracle appears only as a separately labelled MPPI method using privileged true mapped friction; it is neither an adaptive estimator result nor a fixed-mu sweep point. Sensitivity plots show ID/OOD and each PPO policy separately, with no intervals.

Diagnostic time series select the lowest-scene-seed timeout and success for each family and split, using the lowest available PPO training seed (12100); the rule was fixed before detailed episode inspection. The segment-duration histogram includes all adaptive candidates. Fall plots show every introduced-fall pair if the total number of introduced-fall cases is below 15, grouped by policy, without selecting dramatic traces. The matched and timing figures use all qualifying table rows and never pool timing sources. Selection metadata accompanies the selected results.

These experiments reuse fixed simulator scenes, frozen policies and one local CPU host. They cannot establish generalization beyond the declared scenes, identify causal mechanisms from endpoint or trace associations, separate every effect of contact/perception/controller proposal, or support hardware safety claims. The parameter sweep changes only the declared effective friction assumption and is not retraining, estimator redesign, threshold relaxation or tuning. Event times in attribution are 40 ms control-record times; they are not continuous-time physical event estimates. A common-prefix divergence comparison reports length differences separately.

Final checks: the extension suite passes **66 tests** (48.71 s), and the original focused suite passes **40 tests** (8.02 s). Each reports 14 pre-existing Matplotlib/Pyparsing deprecation warnings and zero failed tests. One final extension-test attempt was terminated with exit 143 before completion; its partial log is retained, and the completed rerun passes. Test logs and parsed results are retained in `logs/tests_final_*.log` and `audit/test_results_final.json`.

The final preservation audit confirms all **227 v1 files** match the pre-work SHA-256 audit, with no files added or removed and unchanged directory/link inventory and git status. A supplemental complete-repository audit covers **2,887 files**, including `.git` and root `pytest.ini`, unchanged from takeover to final. The earlier audit note records an initial pre-audit plain git-status invocation that changed only the `.git` directory mtime; byte hashes are unchanged. A locale-dependent ordering-only report at takeover was resolved by comparing complete sorted manifests without changing the original baseline. `working/verify_preservation.sh` now returns nonzero on a real mismatch.

All selected artifact hashes pass, and `extensions/` contains no `__pycache__`. Historical final source/doc hashes are recorded in `runs/freeze/ext_v3_final.json`, with the historical publication inventory in `provenance/history/audit/publishable_sha256_final.json`. The combined `extensions/` layout and updated path documentation are frozen in `runs/freeze/ext_v4_extensions_layout.json`; original experiment freezes remain unchanged. Modal was authenticated before this extension but remained unused: zero cloud jobs or apps were started, and there is nothing to stop.
