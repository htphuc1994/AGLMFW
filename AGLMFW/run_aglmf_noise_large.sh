#!/usr/bin/env bash
# The NUS and Scene parts of the original-AGLMF noise-view control (see run_aglmf_noise.sh), run as
# a queue with at most four processes at a time: each dense AGLMF process on these datasets needs
# about 1.1 GB and the machine is memory-bound. Process ids given as arguments are waited for first.
# Tags aglmfnoise_<ds>_<part> (seeds a 1-3, b 4-6, c 7-8, d 9-10); rows append to existing files.
set -u
cd "$(dirname "$0")"
mkdir -p results_rev1/logs
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

part() {  # part <dataset> <seeds> <part letter>
  local tag="aglmfnoise_$1_$3"
  octave-cli -q --eval "try, run_experiments(struct('datasets', {{'$1'}}, 'rules', {{'AGLMF'}}, 'lambdas', 1e-4, 'seeds', $2, 'tag', '$tag', 'noiseView', true)); catch err, fprintf(2, 'FAILED $tag: %s\n', err.message); end" \
    > "results_rev1/logs/$tag.log" 2>&1
}
export -f part

for pid in "$@"; do
  while kill -0 "$pid" 2>/dev/null; do sleep 30; done
done
echo "queue starts at $(date +%H:%M)"
printf '%s\n' "NUS 1:3 a" "Scene 1:3 a" "NUS 4:6 b" "Scene 4:6 b" \
              "NUS 7:8 c" "Scene 7:8 c" "NUS 9:10 d" "Scene 9:10 d" |
  xargs -P 4 -L 1 bash -c 'part "$@"' _
echo "queue finished at $(date +%H:%M)"
