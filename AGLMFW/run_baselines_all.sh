#!/usr/bin/env bash
# Competing methods on the nine benchmarks under the revision protocol (run_baselines.m).
# One Octave process per method, data sets from small to large, one BLAS thread each.
# Methods whose result depends on the seed (k-means) run with seeds 1-10; GMC, MVGL and LMVSC are
# deterministic (LMVSC fixes its own seed), so they run once and that run stands for every seed.
# For AMGL, AWP and co-training the seed-independent part is computed once per data set (cached
# in the adapter), so their time_s for seeds 2-10 covers only the seeded step.
# Needs the third-party code (baselines/fetch_baselines.sh) and the Octave statistics package.
# Results: results_rev1/runs_base_<method>.csv; logs: results_rev1/logs/base_<method>.log
set -u
cd "$(dirname "$0")"
mkdir -p results_rev1/logs
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
DS="{{'CESC','3sources','Yale','BRCA','ORL','NGs','COIL20','NUS','Scene'}}"

run() {  # run <method> <seeds>
  octave-cli -q --eval "try, run_baselines(struct('datasets', $DS, 'methods', {{'$1'}}, 'seeds', $2, 'tag', 'base_$1')); catch err, fprintf(2, 'FAILED base_$1: %s\n', err.message); end" \
    > "results_rev1/logs/base_$1.log" 2>&1 &
}
echo "baselines start at $(date +%H:%M)"
for m in AMGL AWP CoReg AASC CoTraining; do run "$m" "1:10"; done
for m in GMC MVGL LMVSC; do run "$m" "1"; done
wait
echo "baselines finished at $(date +%H:%M)"
grep -l FAILED results_rev1/logs/base_*.log 2>/dev/null || echo "no FAILED lines"
