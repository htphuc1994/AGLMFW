#!/usr/bin/env bash
# Second round of revision experiments, with the row-normalised fidelity target
# (AGLMFW option target = 'rownorm'; recorded as target=rownorm in the hyper column).
#
# Why: the rows of M_v lie on the simplex, but the rows of the symmetrically normalised input
# graph A_v sum to anything from about 0.5 to 2. With A_v itself as the l1 target, each view's
# loss is dominated by that unavoidable row-sum gap, so the view weights ranked the views by
# degree irregularity (Spearman -1 on all nine datasets) and a pure-noise view received the
# largest weight. The row-normalised target diag(A_v 1)^-1 A_v has the same edges and is feasible.
#
# Experiments (all 13 rules, seeds 1-10):
#   rn_<ds>        lambda in {1e-4, 1e-3, 0.01, 0.1, 1, 10, 100}          main results
#   abl_rn_<ds>    graph update switched off, lambda = 1                  ablation
#   noise_rn_<ds>  a 100-dimensional pure-noise view appended, same grid   robustness
# NUS and Scene, the two largest datasets, run main and noise experiments in separate processes.
# Each experiment is wrapped in try/catch so that one failure does not stop the others.
# Logs: results_rev1/logs/rn_<ds>.log and noise_rn_<ds>.log
set -u
cd "$(dirname "$0")"
mkdir -p results_rev1/logs
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1   # asks for one BLAS thread; the Homebrew OpenBLAS used here ignores it (see README)
LAMS='[0.0001 0.001 0.01 0.1 1 10 100]'
H="struct('target', 'rownorm', 'smoothing', 'standard', 'viewScale', 'none')"   # explicit: v3 is now the default
HA="struct('target', 'rownorm', 'smoothing', 'standard', 'viewScale', 'none', 'updateGraph', false)"

job() {  # job <dataset> <tag> <further run_experiments fields>
  echo "try, run_experiments(struct('datasets', {{'$1'}}, 'seeds', 1:10, 'tag', '$2', $3)); catch err, fprintf(2, 'FAILED $2: %s\n', err.message); end;"
}

for ds in CESC 3sources Yale BRCA ORL NGs COIL20 Scene NUS; do
  main=$(job "$ds" "rn_$ds" "'lambdas', $LAMS, 'hyper', $H")
  abl=$(job "$ds" "abl_rn_$ds" "'lambdas', 1, 'hyper', $HA")
  noise=$(job "$ds" "noise_rn_$ds" "'lambdas', $LAMS, 'hyper', $H, 'noiseView', true")
  if [ "$ds" = NUS ] || [ "$ds" = Scene ]; then
    octave-cli -q --eval "$main $abl" > "results_rev1/logs/rn_$ds.log" 2>&1 &
    octave-cli -q --eval "$noise" > "results_rev1/logs/noise_rn_$ds.log" 2>&1 &
  else
    octave-cli -q --eval "$main $abl $noise" > "results_rev1/logs/rn_$ds.log" 2>&1 &
  fi
done
wait
echo "row-normalised experiments finished"
