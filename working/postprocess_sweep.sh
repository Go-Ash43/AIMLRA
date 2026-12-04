#!/usr/bin/env bash
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)/env.sh"
cd "$W/working"
for family in mppi ppo; do
  for tag in 0p060 0p080 0p100 0p200; do
    "$PY" -m edgeslide_ext.compare variants --adaptive "$W/runs/main/${family}_adaptive" --fixed "$W/runs/sweep/${family}_mu${tag}" --output "$W/runs/analysis/sweep_compare/${family}_mu${tag}" > "$W/logs/compare_${family}_mu${tag}.log" 2>&1
  done
done
args=()
for family in mppi ppo; do
  args+=(--run "$W/runs/main/${family}_adaptive" --run "$W/runs/main/${family}_fixed005")
  for tag in 0p060 0p080 0p100 0p200; do
    args+=(--run "$W/runs/sweep/${family}_mu${tag}")
  done
done
"$PY" -m edgeslide_ext.matched sensitivity "${args[@]}" --oracle --output "$W/runs/analysis/sensitivity" > "$W/logs/sensitivity_table.log" 2>&1
"$PY" -m edgeslide_ext.figures --sensitivity "$W/runs/analysis/sensitivity" --output "$W/runs/analysis/figures_sensitivity" > "$W/logs/sensitivity_figure.log" 2>&1
