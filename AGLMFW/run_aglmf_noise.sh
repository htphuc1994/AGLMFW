#!/usr/bin/env bash
# Control for the corrupted-view experiment: the original AGLMF code with the same appended
# pure-noise view as the noise_rn_<ds> runs of AGLMFW (100-dimensional Gaussian, rng(12345)),
# the same seeds 1-10 and the same lambda as the clean AGLMF runs (1e-4).
#
# Tags are aglmfnoise_<ds>[_part], so the files runs_aglmfnoise_*.csv never match the clean
# baseline pattern runs_aglmf_*.csv. COIL20, NUS and Scene are split by seed across processes
# (about 5, 45 and 40 minutes per run), each process writing to its own file.
# The noise-view caches already exist, so no process writes to results_rev1/cache.
# Logs: results_rev1/logs/aglmfnoise_<tag>.log
set -u
cd "$(dirname "$0")"
mkdir -p results_rev1/logs
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1   # asks for one BLAS thread; the Homebrew OpenBLAS used here ignores it (see README)

job() {  # job <datasets as an Octave cell> <seeds> <tag>
  octave-cli -q --eval "try, run_experiments(struct('datasets', {$1}, 'rules', {{'AGLMF'}}, 'lambdas', 1e-4, 'seeds', $2, 'tag', '$3', 'noiseView', true)); catch err, fprintf(2, 'FAILED $3: %s\n', err.message); end" \
    > "results_rev1/logs/$3.log" 2>&1 &
}

job "{'CESC', '3sources', 'Yale', 'ORL', 'NGs', 'BRCA'}" 1:10 aglmfnoise_small
job "{'COIL20'}" 1:5  aglmfnoise_COIL20_a
job "{'COIL20'}" 6:10 aglmfnoise_COIL20_b
for ds in NUS Scene; do
  job "{'$ds'}" 1:3  "aglmfnoise_${ds}_a"
  job "{'$ds'}" 4:6  "aglmfnoise_${ds}_b"
  job "{'$ds'}" 7:8  "aglmfnoise_${ds}_c"
  job "{'$ds'}" 9:10 "aglmfnoise_${ds}_d"
done
wait
echo "AGLMF noise-view control finished"
