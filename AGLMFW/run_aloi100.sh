#!/usr/bin/env bash
# Large-scale experiment for reviewer comment R11.3: ALOI-100 (10,800 samples, four views, 100
# clusters), built by large_data/make_aloi100.py into ../datasets/ALOI100.mat.
# Revised model (the default), the seven weighting rules of the main text, lambda in {1, 3, 10},
# seeds 1-10, with the sparse graph construction (prepare_views_large.m). One Octave process per
# rule; each needs about 1.6 GB, and one run takes about a minute.
# Results: results_rev1/runs_aloi100_<rule>.csv; logs: results_rev1/logs/aloi100_<rule>.log
set -u
cd "$(dirname "$0")"
mkdir -p results_rev1/logs
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1   # asks for one BLAS thread; the Homebrew OpenBLAS used here ignores it (see README)

# Build the graphs and warm starts once, so the parallel jobs share the cache
octave-cli -q --eval "run_experiments(struct('datasets', {{'ALOI100'}}, 'rules', {{'Uniform'}}, 'lambdas', 1, 'seeds', 1, 'prep', 'sparse', 'tag', 'aloi100_cache', 'outDir', 'results_rev1'))" \
  > results_rev1/logs/aloi100_cache.log 2>&1

for rule in Uniform InverseResidual Entropy Quadratic Sparsemax Entmax15 Hedge; do
  octave-cli -q --eval "try, run_experiments(struct('datasets', {{'ALOI100'}}, 'rules', {{'$rule'}}, 'lambdas', [1 3 10], 'seeds', 1:10, 'prep', 'sparse', 'tag', 'aloi100_$rule')); catch err, fprintf(2, 'FAILED aloi100_$rule: %s\n', err.message); end" \
    > "results_rev1/logs/aloi100_$rule.log" 2>&1 &
done
wait
echo "ALOI-100 runs finished at $(date +%H:%M)"
grep -l FAILED results_rev1/logs/aloi100_*.log 2>/dev/null || echo "no FAILED lines"
