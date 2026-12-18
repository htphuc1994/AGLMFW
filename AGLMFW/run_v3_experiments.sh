#!/usr/bin/env bash
# Third round of revision experiments: the row-normalised target plus two further corrections,
# both opt-in AGLMFW options recorded in the hyper column:
#   smoothing = 'shifted'  sqrt(x^2 + eps^2) - eps, so the smoothing adds no constant n^2*eps to
#                          every view's loss (that constant flattened the weights at small lambda,
#                          making lambda act as an accidental temperature);
#   viewScale = 'energy'   each view's loss is divided by ||A_v||_F^2. Without it the losses are
#                          dominated by each graph's edge energy, not by how well the shared
#                          embedding explains the view, and on 3sources and NGs a pure-noise view
#                          received the largest weight even with the row-normalised target.
# With these options, every lambda <= 1 gives the same result (the l1 graph update leaves the
# graph unchanged), so the grid starts at 1 (no graph learning) and probes stronger updates.
#
# Experiments (all 13 rules, seeds 1-10):
#   v3_<ds>        lambda in {1, 3, 10, 30, 100}                        main results
#   abl_v3_<ds>    graph update switched off (lambda cancels)            ablation
#   noise_v3_<ds>  a 100-dimensional pure-noise view appended, same grid   robustness
# NUS and Scene start at once (main+ablation and noise in separate processes). The other seven
# datasets start when the earlier jobs whose process ids are given as arguments have exited,
# to keep the number of parallel Octave processes at about 12 (the machine is memory-bound).
# Logs: results_rev1/logs/v3_<ds>.log and noise_v3_<ds>.log
set -u
cd "$(dirname "$0")"
mkdir -p results_rev1/logs
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1   # asks for one BLAS thread; the Homebrew OpenBLAS used here ignores it (see README)
LAMS='[1 3 10 30 100]'
H="struct('target', 'rownorm', 'smoothing', 'shifted', 'viewScale', 'energy')"
HA="struct('target', 'rownorm', 'smoothing', 'shifted', 'viewScale', 'energy', 'updateGraph', false)"

job() {  # job <dataset> <tag> <further run_experiments fields>
  echo "try, run_experiments(struct('datasets', {{'$1'}}, 'seeds', 1:10, 'tag', '$2', $3)); catch err, fprintf(2, 'FAILED $2: %s\n', err.message); end;"
}
cmds() {  # sets main, abl and noise for dataset $1
  main=$(job "$1" "v3_$1" "'lambdas', $LAMS, 'hyper', $H")
  abl=$(job "$1" "abl_v3_$1" "'lambdas', 10, 'hyper', $HA")
  noise=$(job "$1" "noise_v3_$1" "'lambdas', $LAMS, 'hyper', $H, 'noiseView', true")
}

echo "phase 1 (NUS, Scene) at $(date +%H:%M)"
for ds in NUS Scene; do
  cmds "$ds"
  octave-cli -q --eval "$main $abl" > "results_rev1/logs/v3_$ds.log" 2>&1 &
  octave-cli -q --eval "$noise" > "results_rev1/logs/noise_v3_$ds.log" 2>&1 &
done

for pid in "$@"; do                       # wait for the earlier jobs (not children of this shell)
  while kill -0 "$pid" 2>/dev/null; do sleep 30; done
done
echo "phase 2 (seven smaller datasets) at $(date +%H:%M)"
for ds in COIL20 ORL NGs BRCA Yale 3sources CESC; do
  cmds "$ds"
  octave-cli -q --eval "$main $abl $noise" > "results_rev1/logs/v3_$ds.log" 2>&1 &
done
wait
echo "v3 experiments finished at $(date +%H:%M)"
