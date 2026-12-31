#!/usr/bin/env bash
# The robustness experiment with five more draws of the noise view: rng(12346) to rng(12350) in place of
# rng(12345). Everything else is as in the noise_v3_ and aglmfnoise_ runs: nine datasets, AGLMFW with all
# 13 rules, lambda in {1, 3, 10, 30, 100} and seeds 1-10, and the original AGLMF with lambda = 1e-4 (as the
# rule AGLMFvec, which gives the results of AGLMF.m in less time).
#
# Results and logs go to results_rev1/noise_draws/<draw>/ under the file names of results_rev1/, so the analysis of
# one draw is that of the main experiment with another --results folder; analysis/noise_draws.py runs it for
# every draw and compares them.
#
# Needs about nine processor hours per draw and 1.7 GB for each AGLMF process on NUS or Scene.
# Usage: caffeinate -ims ./run_noise_draws.sh [draw ...]
set -u
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1   # one BLAS thread per process (see README)
[ $# -gt 0 ] || set -- 12346 12347 12348 12349 12350
sets="NUS Scene COIL20 ORL BRCA 3sources Yale CESC NGs"

for draw in "$@"; do
  out="results_rev1/noise_draws/$draw"
  mkdir -p "$out/logs"
  octave-cli -q --eval "noise_draw_cache(strsplit('$sets', ' '), $draw, '$out')" || exit 1
done

one() {  # one <draw> <dataset> <method>
  local out="results_rev1/noise_draws/$1" cfg
  if [ "$3" = AGLMF ]; then cfg="'rules', {{'AGLMFvec'}}, 'lambdas', 1e-4, 'tag', 'aglmfnoise_$2'"
  else cfg="'lambdas', [1 3 10 30 100], 'tag', 'noise_v3_$2'"; fi
  octave-cli -q --eval "run_experiments(struct('datasets', {{'$2'}}, $cfg, 'noiseView', true, 'outDir', '$out'))" \
    > "$out/logs/$3_$2.log" 2>&1 || echo "FAILED: $3 on $2, draw $1" >&2
}
export -f one
for draw in "$@"; do for ds in $sets; do echo "$draw $ds AGLMFW"; echo "$draw $ds AGLMF"; done; done |
  xargs -P 10 -L 1 bash -c 'one "$0" "$1" "$2"'
echo "noise draws finished: $*"
