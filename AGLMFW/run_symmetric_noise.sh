#!/usr/bin/env bash
# The corrupted-view experiment for the symmetric fidelity target (the model as submitted), to set
# beside noise_rn_<ds> (row-normalised target). Same appended pure-noise view, all 13 rules,
# seeds 1-10, lambda in {0.01, 1}; the hyper column records target=symmetric. Smoothing and view
# scaling are set explicitly because AGLMFW now defaults to the revised model (v3).
# It documents across all nine datasets how the row-sum artefact steers weight to the noise view.
# Tags are noise_sym_<ds>[_part]; NUS is split by lambda across two processes.
# Logs: results_rev1/logs/noise_sym_<part>.log
set -u
cd "$(dirname "$0")"
mkdir -p results_rev1/logs
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1   # asks for one BLAS thread; the Homebrew OpenBLAS used here ignores it (see README)
H="struct('target', 'symmetric', 'smoothing', 'standard', 'viewScale', 'none')"

job() {  # job <datasets as an Octave cell> <lambdas> <tag> <log name>
  octave-cli -q --eval "try, run_experiments(struct('datasets', {$1}, 'lambdas', $2, 'seeds', 1:10, 'hyper', $H, 'tag', '$3', 'noiseView', true)); catch err, fprintf(2, 'FAILED $3: %s\n', err.message); end" \
    > "results_rev1/logs/$4.log" 2>&1 &
}

job "{'COIL20', 'CESC', 'Yale'}"           "[0.01 1]" noise_sym_a     noise_sym_a
job "{'ORL', 'BRCA', 'NGs', '3sources'}"   "[0.01 1]" noise_sym_b     noise_sym_b
job "{'Scene'}"                            "[0.01 1]" noise_sym_Scene noise_sym_Scene
job "{'NUS'}"                              0.01       noise_sym_NUS_a noise_sym_NUS_a
job "{'NUS'}"                              1          noise_sym_NUS_b noise_sym_NUS_b
wait
echo "symmetric-target noise experiment finished"
