#!/usr/bin/env bash
# Temperature sensitivity of the weighting rules under the corrected model (v3: row-normalised
# target, shifted smoothing, per-view energy scaling), for the reviewers' hyperparameter requests.
# Under v3 the graph update is idle at lambda = 1 (M_v = A_v), so lambda = 1 isolates the weighting.
# Each rule family is swept over the same log grid of its temperature, {0.01, 0.03, 0.1, 0.3, 1, 3}:
#   Entropy    tau     soft-min (default 0.1)
#   Quadratic  gamma   L2 regulariser (default 0.05; gamma = 0.5 is Sparsemax)
#   Entmax15   tauEnt  Tsallis 1.5 (default 1)
#   Hedge      eta     online exponentiated weights (default 0.5)
# All nine datasets, seeds 1-10, clean and with the pure-noise view (4 x 6 x 2 = 48 settings).
# Tags: tsens_v3_<rule>_<param><value>_<part> and tsens_noise_v3_..._<part>, where part a holds the
# seven smaller datasets and part b holds NUS and Scene. The two parts run as separate queues (at
# most PA and PB processes, default 4 and 2) so that few of the larger, memory-hungry datasets run
# at once. Process ids given as arguments are waited for first. Logs: results_rev1/logs/<tag>.log
# Example: PA=3 PB=1 ./run_temperature_sweep.sh
set -u
cd "$(dirname "$0")"
mkdir -p results_rev1/logs
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1   # asks for one BLAS thread; the Homebrew OpenBLAS used here ignores it (see README)

sweep_job() {  # sweep_job <rule> <param> <value> <noise 0|1> <part a|b>
  local pre="tsens_v3" nv="false" ds="{{'COIL20', 'ORL', 'NGs', 'BRCA', 'Yale', '3sources', 'CESC'}}"
  if [ "$4" = 1 ]; then pre="tsens_noise_v3"; nv="true"; fi
  if [ "$5" = b ]; then ds="{{'NUS', 'Scene'}}"; fi
  local tag="${pre}_$1_$2$3_$5"
  octave-cli -q --eval "try, run_experiments(struct('datasets', $ds, 'rules', {{'$1'}}, 'lambdas', 1, 'seeds', 1:10, 'tag', '$tag', 'noiseView', $nv, 'hyper', struct('target', 'rownorm', 'smoothing', 'shifted', 'viewScale', 'energy', '$2', $3))); catch err, fprintf(2, 'FAILED $tag: %s\n', err.message); end" \
    > "results_rev1/logs/$tag.log" 2>&1
}
export -f sweep_job

settings() {  # one line per setting, for part $1
  for nv in 0 1; do
    for spec in "Entropy tau" "Quadratic gamma" "Entmax15 tauEnt" "Hedge eta"; do
      for val in 0.01 0.03 0.1 0.3 1 3; do
        echo "$spec $val $nv $1"
      done
    done
  done
}

for pid in "$@"; do                       # wait for earlier jobs (not children of this shell)
  while kill -0 "$pid" 2>/dev/null; do sleep 30; done
done
echo "sweep starts at $(date +%H:%M)"
settings a | xargs -P "${PA:-4}" -L 1 bash -c 'sweep_job "$@"' _ &
settings b | xargs -P "${PB:-2}" -L 1 bash -c 'sweep_job "$@"' _ &
wait
echo "sweep finished at $(date +%H:%M)"
