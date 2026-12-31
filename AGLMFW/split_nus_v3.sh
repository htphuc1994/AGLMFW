#!/usr/bin/env bash
# Splits the two NUS jobs of the v3 grid (run_v3_experiments.sh), the slowest of the grid, across
# two processes each. A second process runs the last six rules in its own files (tags v3_NUS_r and
# noise_v3_NUS_r). When an original process reaches Sparsemax, its first rule in that set, it is
# stopped; the graph-update-off ablation it would have run next is then run on its own.
# Any configuration run by both processes is a duplicate; runs are deterministic and the analysis
# scripts drop duplicates.
# Usage: ./split_nus_v3.sh <pid of the v3_NUS process> <pid of the noise_v3_NUS process>
set -u
cd "$(dirname "$0")"
mkdir -p results_rev1/logs
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
H="struct('target', 'rownorm', 'smoothing', 'shifted', 'viewScale', 'energy')"
HA="struct('target', 'rownorm', 'smoothing', 'shifted', 'viewScale', 'energy', 'updateGraph', false)"
LAMS='[1 3 10 30 100]'
RULES="{'Entmax15', 'UCB', 'EntropyAdam', 'Tempered', 'Quadratic', 'Sparsemax'}"

run() {  # run <tag> <further run_experiments fields>
  octave-cli -q --eval "try, run_experiments(struct('datasets', {{'NUS'}}, 'seeds', 1:10, 'tag', '$1', $2)); catch err, fprintf(2, 'FAILED $1: %s\n', err.message); end" \
    > "results_rev1/logs/$1.log" 2>&1
}

healthy() {  # healthy <tag>: the replacement process has written rows and logged no failure
  [ -f "results_rev1/runs_$1.csv" ] && [ "$(wc -l < "results_rev1/runs_$1.csv")" -gt 1 ] &&
    ! grep -q FAILED "results_rev1/logs/$1.log"
}

stop_at_sparsemax() {  # stop_at_sparsemax <pid> <csv> <replacement tag>
  while kill -0 "$1" 2>/dev/null; do
    if grep -q ',AGLMFW,Sparsemax,' "$2"; then
      if healthy "$3"; then
        kill "$1"
        echo "stopped process $1 at Sparsemax ($(date +%H:%M))"
        return 0
      fi
      echo "replacement $3 is not healthy: process $1 left to finish all rules"
      return 1
    fi
    sleep 15
  done
  echo "process $1 ended before reaching Sparsemax"
  return 1
}

run v3_NUS_r "'rules', {$RULES}, 'lambdas', $LAMS, 'hyper', $H" &
run noise_v3_NUS_r "'rules', {$RULES}, 'lambdas', $LAMS, 'hyper', $H, 'noiseView', true" &
sleep 120                                 # give the replacements time to write their first rows
(stop_at_sparsemax "$1" results_rev1/runs_v3_NUS.csv v3_NUS_r && run abl_v3_NUS_split "'lambdas', 10, 'hyper', $HA") &
stop_at_sparsemax "$2" results_rev1/runs_noise_v3_NUS.csv noise_v3_NUS_r &
wait
echo "NUS split finished at $(date +%H:%M)"
