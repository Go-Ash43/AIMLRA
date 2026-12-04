#!/usr/bin/env bash
set -u
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)/env.sh"
cd $W/working; M=$W/runs/main; A=$W/runs/analysis; mkdir -p $A
for f in mppi ppo; do
  $PY -m edgeslide_ext.compare validate --family $f --run $M/${f}_adaptive --output $A/validate_${f}_adaptive.json > $W/logs/post_validate_$f.log 2>&1; echo "validate $f exit=$?"
  $PY -m edgeslide_ext.compare variants --adaptive $M/${f}_adaptive --fixed $M/${f}_fixed005 --output $A/variants_$f > $W/logs/post_variants_$f.log 2>&1; echo "variants $f exit=$?"
done
$PY -m edgeslide_ext.matched --adaptive $M/mppi_adaptive --fixed $M/mppi_fixed005 --adaptive $M/ppo_adaptive --fixed $M/ppo_fixed005 --reference auto --output $A/matched > $W/logs/post_matched.log 2>&1; echo "matched exit=$?"
$PY -m edgeslide_ext.diag_analysis --runs $M/mppi_adaptive $M/mppi_fixed005 $M/ppo_adaptive $M/ppo_fixed005 --output $A/diagnostics > $W/logs/post_diag.log 2>&1; echo "diag exit=$?"
