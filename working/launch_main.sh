#!/usr/bin/env bash
# Coordinator: main 640-episode matched batch. Usage: launch_main.sh <freeze-label>
set -u
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)/env.sh"
cd $W/working
FZ=$W/runs/freeze/$1.json
mkdir -p $W/runs/main $W/runs/freeze
[ -f $FZ ] || $PY -m edgeslide_ext.freeze --output $FZ --label "$1"
echo "start $(date -Iseconds) freeze=$FZ" >> $W/logs/main_progress.log
# MPPI: 2 variants concurrently x 2 workers x 4 rollout threads = 16 threads
( $PY -m edgeslide_ext.ablation --family mppi --variant adaptive --workers 2 --diagnostics --freeze $FZ --label main --output $W/runs/main/mppi_adaptive > $W/logs/main_mppi_adaptive.log 2>&1; echo "mppi_adaptive exit=$? $(date -Iseconds)" >> $W/logs/main_progress.log ) &
( $PY -m edgeslide_ext.ablation --family mppi --variant fixed005 --workers 2 --diagnostics --freeze $FZ --label main --output $W/runs/main/mppi_fixed005 > $W/logs/main_mppi_fixed005.log 2>&1; echo "mppi_fixed005 exit=$? $(date -Iseconds)" >> $W/logs/main_progress.log ) &
wait
# PPO: 2 variants concurrently x 7 single-thread workers
( $PY -m edgeslide_ext.ablation --family ppo --variant adaptive --workers 7 --diagnostics --freeze $FZ --label main --output $W/runs/main/ppo_adaptive > $W/logs/main_ppo_adaptive.log 2>&1; echo "ppo_adaptive exit=$? $(date -Iseconds)" >> $W/logs/main_progress.log ) &
( $PY -m edgeslide_ext.ablation --family ppo --variant fixed005 --workers 7 --diagnostics --freeze $FZ --label main --output $W/runs/main/ppo_fixed005 > $W/logs/main_ppo_fixed005.log 2>&1; echo "ppo_fixed005 exit=$? $(date -Iseconds)" >> $W/logs/main_progress.log ) &
wait
echo "done $(date -Iseconds)" >> $W/logs/main_progress.log
