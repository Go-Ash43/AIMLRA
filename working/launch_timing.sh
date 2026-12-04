#!/usr/bin/env bash
# Dedicated low-concurrency timing cohort: predeclared first 10 ID + first 10 OOD scenes by seed
# (3000-3009, 4000-4009), workers=1, one batch at a time, nothing else launched by the coordinator.
set -u
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)/env.sh"
cd $W/working; FZ=$W/runs/freeze/ext_v1_main.json; T=$W/runs/timing; mkdir -p $T
S="3000 3001 3002 3003 3004 3005 3006 3007 3008 3009 4000 4001 4002 4003 4004 4005 4006 4007 4008 4009"
for v in adaptive fixed005; do
  $PY -m edgeslide_ext.ablation --family mppi --variant $v --seeds $S --workers 1 --freeze $FZ --label timing_serial --output $T/mppi_$v > $W/logs/timing_mppi_$v.log 2>&1; echo "timing mppi $v exit=$? $(date -Iseconds)" >> $W/logs/timing_progress.log
done
for v in adaptive fixed005; do
  $PY -m edgeslide_ext.ablation --family ppo --variant $v --seeds $S --workers 1 --freeze $FZ --label timing_serial --output $T/ppo_$v > $W/logs/timing_ppo_$v.log 2>&1; echo "timing ppo $v exit=$? $(date -Iseconds)" >> $W/logs/timing_progress.log
done
echo "done $(date -Iseconds)" >> $W/logs/timing_progress.log
