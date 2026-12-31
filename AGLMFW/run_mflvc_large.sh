#!/usr/bin/env bash
# MFLVC on NUS (seeds 2-10; seed 1 is in part c) and Scene (seeds 1-10) as two processes, so the
# two largest data sets run in parallel; then score both parts.
set -u
cd "$(dirname "$0")"
mkdir -p results_rev1/logs
PY=../.venv-mflvc/bin/python
$PY -I baselines/run_mflvc.py --datasets NUS --seeds 2 3 4 5 6 7 8 9 10 --tag base_MFLVC_c2 > results_rev1/logs/base_MFLVC_c2.log 2>&1 &
$PY -I baselines/run_mflvc.py --datasets Scene --tag base_MFLVC_d > results_rev1/logs/base_MFLVC_d.log 2>&1 &
wait
for part in c2 d; do
  octave-cli -q --eval "addpath('baselines'); score_labels('base_MFLVC_$part')" >> results_rev1/logs/base_MFLVC_score.log 2>&1
done
echo "MFLVC large parts finished at $(date +%H:%M)"
