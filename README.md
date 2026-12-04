# AIMLRA v1 with the completed research extensions

This is a complete combined distribution of the original edge-slide v1 project and its completed fixed-friction, estimator-diagnostic, matched-outcome, sensitivity and timing extensions. The included v1 assets, calibration, frozen scenes, PPO checkpoints and archived references make the project independent of the original installation. Python dependencies still need a compatible Python 3.11 environment.

The original code remains in `v1/`; the extension imports it through `EDGE_SLIDE_V1`. There is no overlay or rewrite of the original controllers. All 227 v1 files remain byte-identical to their audited source copies. Extension code and tests retain their audited contents; documentation and setup paths use `extensions/` in this combined layout.

## Included material

- `v1/`: complete original project, including source, tests, assets, calibration, scene manifests, policy checkpoints, archived references, documentation and media.
- `extensions/`: complete extension source, tests, detailed research README and 29 selected result artifacts.
- `runs/`: raw main, declared sensitivity, serial timing and B3 runs, analysis outputs and source freezes. Development/smoke runs and caches are excluded.
- `working/`: portable environment setup, central launch/post-processing helpers, selected-results exporter, test runner and integrity verifier.
- `provenance/history/`: unchanged historical audit and log evidence. Absolute paths in historical raw protocols/logs describe the original execution environment; they are not runtime dependencies.
- `LICENSE` and the v1 asset license/notice files: retained from the original distribution.

See [the original project documentation](v1/project.md) for the simulator and original methods and [the extension report](extensions/README.md) for full findings, limitations, cohort counts and analysis commands. The extension report uses the combined directory name; its historical workspace audit/log paths refer to `provenance/history/`. Use this root README for portable setup. No cloud jobs were started; Modal was unused.

## Setup and tests

The pinned requirements target Python 3.11 on Linux x86_64. They include MuJoCo, CPU Torch, Stable-Baselines3, plotting and pytest. From the combined project root, create a suitable environment if needed:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
export PY=python
source working/env.sh
cd "$W/working"
./run_tests.sh
./verify_preservation.sh
```

The packaging process does not install dependencies or change the existing environment. `run_tests.sh` runs the full 70-test extension suite and the 40 original focused tests used to validate the research extension. The rest of the original tests remain included; they have not been rerun as part of packaging. Runtime caches and logs stay outside `v1/` and `extensions/`. Source the environment helper before running Python, and run from `$W/working`.

`MANIFEST.sha256.json` records the shipped payload. Verification checks its file hashes and rejects additional source files. Runtime caches, new output directories and validation logs are intentionally outside that immutable payload. The bundled verifier operates on this combined distribution and does not access the old protected installation. Historical audits retain their original scope: 227 v1 files from pre-work, and 2,887 original-repository files from takeover to final.

## Reproduce recorded analyses

These commands use only the bundled evidence and create new outputs:

```bash
source working/env.sh   # run this line from the combined project root
cd "$W/working"
"$PY" -m edgeslide_ext.matched \
  --adaptive "$W/runs/main/mppi_adaptive" --fixed "$W/runs/main/mppi_fixed005" \
  --adaptive "$W/runs/main/ppo_adaptive" --fixed "$W/runs/main/ppo_fixed005" \
  --reference auto --output "$W/outputs/matched"
args=()
for family in mppi ppo; do
  args+=(--run "$W/runs/main/${family}_adaptive" --run "$W/runs/main/${family}_fixed005")
  for tag in 0p060 0p080 0p100 0p200; do
    args+=(--run "$W/runs/sweep/${family}_mu${tag}")
  done
done
"$PY" -m edgeslide_ext.matched sensitivity "${args[@]}" --oracle --output "$W/outputs/sensitivity"
"$PY" -m edgeslide_ext.attribution --a "$W/runs/b3/ppo_B3" --b "$W/runs/main/ppo_adaptive" \
  --a-label B3 --b-label N3 --validate-a ppo --output "$W/outputs/attribution"
"$PY" -m edgeslide_ext.figures --matched "$W/outputs/matched" \
  --timing "$W/runs/analysis/timing" --sensitivity "$W/outputs/sensitivity" \
  --output "$W/outputs/figures"
```

The existing timing table is an archived measurement of its recorded host/configuration. Rendering that table on a new host does not remeasure timing. To measure a new host, run a new serial timing cohort and analyze it as its own source.

## Reproduce experiments

All raw run destinations must be new. Create a fresh source freeze before a batch and do not edit extension files during compute. This serial batch loop uses at most eight MPPI rollout threads (two workers, four threads each), below the 16-thread limit:

```bash
"$PY" -m edgeslide_ext.freeze --output "$W/outputs/repro_freeze.json" --label combined_repro
for family in mppi ppo; do
  for variant in adaptive fixed005; do
    "$PY" -m edgeslide_ext.ablation --family "$family" --variant "$variant" \
      --workers 2 --diagnostics --freeze "$W/outputs/repro_freeze.json" \
      --output "$W/outputs/main/${family}_${variant}"
  done
  for mu in 0.06 0.08 0.10 0.20; do
    "$PY" -m edgeslide_ext.ablation --family "$family" --variant fixedmu --fixed-mu "$mu" \
      --workers 2 --freeze "$W/outputs/repro_freeze.json" \
      --output "$W/outputs/sweep/${family}_mu${mu}"
  done
done
```

The fixed-mu values are the declared sensitivity settings, not tuning or method selection. No training, estimator redesign or threshold relaxation is needed to reproduce these evaluations. The trained policies share scenes; pooled rows are descriptive and do not represent independent policy-seed replicates. Trace associations do not establish causes, and offline compute timing does not establish real-time hardware safety.

## Packaging validation

The assembled copy passes 66 extension tests and 40 original focused tests. Reanalysis of the bundled evidence reproduces all 45 matched-summary and 75 sensitivity rows exactly, and the completed extension source freeze matches. Validation records are in `provenance/packaging/validation.json`. An initial missing-pytest-cache setup error was corrected in the portable environment helper; both completed suites pass. The original installation remains untouched.

The extension directory is named `extensions/` in this distribution. Historical runs and provenance retain the directory names recorded at execution time. The layout rename is frozen in `runs/freeze/ext_v4_extensions_layout.json`; report-media code and tests are frozen in `runs/freeze/ext_v5_report_media.json`. Historical experiment freezes are unchanged.

## Detailed project report and verified animations

See [PROJECT_REPORT.md](PROJECT_REPORT.md) for the complete date-free project report, including original methods, calibration, training provenance, fixed-friction ablation, sensitivity, matched falls, timing, limitations and reproducibility commands. The [animation selection](media/results/selection.json) documents six paired comparisons, each supplied in 3D and planar form. All 12 displayed case replays match their scientific source rows and 732 trajectory-array digests exactly. Current validation passes 70 extension and 40 original focused tests.

The [mathematical foundations](PROJECT_REPORT.md#mathematical-foundations-and-notation), [B3/N3 explanation](PROJECT_REPORT.md#b3-and-n3-at-a-glance) and [glossary](PROJECT_REPORT.md#glossary-of-project-terms-and-symbols) give implementation-specific equations, assumptions, terms, symbols and units. The equation audit is reproducible with `working/audit_math_foundations.py`.
