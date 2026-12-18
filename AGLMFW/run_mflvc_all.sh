#!/usr/bin/env bash
# MFLVC (deep contrastive baseline) on the nine benchmarks, seeds 1-10, three processes with two
# threads each (CPU). Needs ../.venv-mflvc (Python 3.12 with torch, scikit-learn, scipy, numpy).
# Each process writes labels_base_MFLVC_<part>.csv and times_base_MFLVC_<part>.csv; then
# score_labels.m scores them with the same metrics code as every other method.
set -u
cd "$(dirname "$0")"
mkdir -p results_rev1/logs
PY=../.venv-mflvc/bin/python
echo "MFLVC start at $(date +%H:%M)"
$PY -I baselines/run_mflvc.py --datasets CESC 3sources Yale BRCA ORL --tag base_MFLVC_a > results_rev1/logs/base_MFLVC_a.log 2>&1 &
$PY -I baselines/run_mflvc.py --datasets NGs COIL20 --tag base_MFLVC_b > results_rev1/logs/base_MFLVC_b.log 2>&1 &
$PY -I baselines/run_mflvc.py --datasets NUS Scene --tag base_MFLVC_c > results_rev1/logs/base_MFLVC_c.log 2>&1 &
wait
for part in a b c; do
  octave-cli -q --eval "addpath('baselines'); score_labels('base_MFLVC_$part')" >> results_rev1/logs/base_MFLVC_score.log 2>&1
done
echo "MFLVC finished at $(date +%H:%M)"
grep -l -E "Traceback|Error" results_rev1/logs/base_MFLVC_*.log 2>/dev/null || echo "no errors"
