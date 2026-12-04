#!/usr/bin/env bash
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)/env.sh"
cd "$W/working"
"$PY" -m edgeslide_ext.matched --a "$W/runs/b3/ppo_B3" --b "$W/runs/main/ppo_adaptive" --a-label B3 --b-label N3 --output "$W/runs/analysis/b3_vs_n3" > "$W/logs/b3_vs_n3_matched.log" 2>&1
"$PY" -m edgeslide_ext.attribution --a "$W/runs/b3/ppo_B3" --b "$W/runs/main/ppo_adaptive" --a-label B3 --b-label N3 --validate-a ppo --output "$W/runs/analysis/attribution" > "$W/logs/attribution.log" 2>&1
