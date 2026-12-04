#!/usr/bin/env bash
# Declared fixed-mu sensitivity sweep (not tuning): mu in {0.06,0.08,0.10,0.20}, identical 80 MPPI N2 + 240 PPO N3 cells.
set -u
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)/env.sh"
cd $W/working; FZ=$W/runs/freeze/$1.json; S=$W/runs/sweep; mkdir -p $S
[ -f $FZ ] || $PY -m edgeslide_ext.freeze --output $FZ --label "$1"
P=$W/logs/sweep_progress.log; echo "start $(date -Iseconds) freeze=$FZ" >> $P
m() { $PY -m edgeslide_ext.ablation --family mppi --variant fixedmu --fixed-mu $1 --workers 2 --freeze $FZ --label sweep --output $S/mppi_mu$2 > $W/logs/sweep_mppi_mu$2.log 2>&1; echo "mppi mu$2 exit=$? $(date -Iseconds)" >> $P; }
p() { $PY -m edgeslide_ext.ablation --family ppo --variant fixedmu --fixed-mu $1 --workers $3 --freeze $FZ --label sweep --output $S/ppo_mu$2 > $W/logs/sweep_ppo_mu$2.log 2>&1; echo "ppo mu$2 exit=$? $(date -Iseconds)" >> $P; }
m 0.06 0p060 & m 0.08 0p080 & wait
m 0.10 0p100 & m 0.20 0p200 & wait
p 0.06 0p060 4 & p 0.08 0p080 4 & p 0.10 0p100 3 & p 0.20 0p200 3 & wait
echo "done $(date -Iseconds)" >> $P
