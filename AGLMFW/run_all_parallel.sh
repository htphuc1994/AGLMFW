#!/bin/bash
# Run the revision experiments for all nine datasets in parallel (one Octave process each).
#   ./run_all_parallel.sh            full grid: 13 rules x 5 lambdas x 10 seeds, plus AGLMF
# Results: results_rev1/runs_grid_<dataset>.csv and runs_aglmf_<dataset>.csv
# Logs:    results_rev1/logs/
# The grid uses the first corrected model (symmetric target, standard smoothing, no view scaling),
# set explicitly here because AGLMFW now defaults to the revised model (v3).
set -u
cd "$(dirname "$0")"
mkdir -p results_rev1/logs
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1   # asks for one BLAS thread; the Homebrew OpenBLAS used here ignores it (see README)
SYM="struct('target', 'symmetric', 'smoothing', 'standard', 'viewScale', 'none')"

DATASETS="NUS Scene COIL20 NGs ORL BRCA Yale 3sources CESC"   # longest first
for ds in $DATASETS; do
  octave-cli -q --eval "run_experiments(struct('datasets', {{'$ds'}}, 'hyper', $SYM, \
    'lambdas', [0.01 0.1 1 10 100], 'seeds', 1:10, 'tag', 'grid_$ds'))" \
    > "results_rev1/logs/grid_$ds.log" 2>&1 &
done
for ds in $DATASETS; do
  octave-cli -q --eval "run_experiments(struct('datasets', {{'$ds'}}, 'rules', {{'AGLMF'}}, \
    'lambdas', 1e-4, 'seeds', 1:10, 'tag', 'aglmf_$ds'))" \
    > "results_rev1/logs/aglmf_$ds.log" 2>&1 &
done
wait
echo "all runs finished"
