#!/usr/bin/env bash
# Review round 2 (December 2026): reruns after the switch of the warm start to the k largest
# eigenvalues (spectral_warm_start.m), and the implementation-matched control AGLMF-eq
# (AGLMF_eq.m). The first revision took the k largest |eigenvalues|, as svds does in AGLMF's own
# code; that differs from the k largest eigenvalues for one view of NGs, two of ORL and the
# appended noise view of 3sources, COIL20, NUS, ORL and Yale. The affected settings are
#   clean:            NGs, ORL
#   with noise view:  3sources, COIL20, NGs, NUS, ORL, Yale
# Their earlier results were moved to results_rev1/superseded_magnitude_warmstart/ and their
# caches switched with rebuild_warm_starts.m. Every experiment that touches them is rerun here
# with the settings and tag pattern of its original launcher (run_v3_experiments.sh,
# run_all_parallel.sh, run_rownorm_experiments.sh, run_symmetric_noise.sh,
# run_temperature_sweep.sh, run_aglmf_noise.sh, the lambda check and the cap-300 check), plus AWP
# on NGs and ORL, which uses the same warm starts. AGLMF-eq runs on all nine data sets, clean
# and with the noise view, at AGLMF's lambda = 1e-4.
# Queue S (PS processes, default 8) runs the sparse jobs and the small dense ones; queue D (PD
# processes, default 4) runs the dense jobs on NUS, Scene and COIL20, which need the most memory.
# Usage: caffeinate -i ./rerun_round2.sh        Logs: results_rev1/logs/<job>.log
set -u
cd "$(dirname "$0")"
J=results_rev1/logs/jobs_round2
rm -rf "$J"; mkdir -p "$J/S" "$J/D"

V3="struct('target', 'rownorm', 'smoothing', 'shifted', 'viewScale', 'energy')"
V3OFF="struct('target', 'rownorm', 'smoothing', 'shifted', 'viewScale', 'energy', 'updateGraph', false)"
SYM="struct('target', 'symmetric', 'smoothing', 'standard', 'viewScale', 'none')"
RN="struct('target', 'rownorm', 'smoothing', 'standard', 'viewScale', 'none')"
RNOFF="struct('target', 'rownorm', 'smoothing', 'standard', 'viewScale', 'none', 'updateGraph', false)"
CAP="struct('target', 'rownorm', 'smoothing', 'shifted', 'viewScale', 'energy', 'maxIter', 300)"
L5='[1 3 10 30 100]'
MAIN7="{{'Uniform', 'InverseResidual', 'Entropy', 'Quadratic', 'Sparsemax', 'Entmax15', 'Hedge'}}"
FIRST7="{{'Uniform', 'InverseResidual', 'Entropy', 'EntropyAdaptive', 'Hedge', 'Power', 'Dirichlet'}}"
LAST6="{{'Entmax15', 'UCB', 'EntropyAdam', 'Tempered', 'Quadratic', 'Sparsemax'}}"   # split_nus_v3.sh
CAP5="{{'Uniform', 'Entropy', 'Quadratic', 'Entmax15', 'Hedge'}}"

n=0
job() {  # job <queue S|D> <name> <Octave code>: one Octave process
  n=$((n + 1))
  printf 'cd %q && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 octave-cli -q --eval %q > %q 2>&1\n' \
    "$PWD" "$3" "results_rev1/logs/$2.log" > "$J/$1/$(printf %03d $n)_$2.sh"
}
rx() {  # rx <tag> <datasets cell> <further fields>: one run_experiments call that logs failures
  printf "try, run_experiments(struct('datasets', %s, 'tag', '%s', %s)); catch err, fprintf(2, 'FAILED %s: %%s\\\\n', err.message); end; " "$2" "$1" "$3" "$1"
}

# --- queue D: dense runs on the three largest data sets (longest first) ---
for s in "a 1:3" "b 4:6" "c 7:8" "d 9:10"; do set -- $s
  job D "aglmfnoise_NUS_$1" "$(rx "aglmfnoise_NUS_$1" "{{'NUS'}}" "'rules', {{'AGLMF'}}, 'lambdas', 1e-4, 'seeds', $2, 'noiseView', true")"
done
for ds in NUS Scene; do
  job D "aglmfeq_$ds" "$(rx "aglmfeq_$ds" "{{'$ds'}}" "'rules', {{'AGLMFeq'}}, 'lambdas', 1e-4")"
  job D "aglmfeqnoise_$ds" "$(rx "aglmfeqnoise_$ds" "{{'$ds'}}" "'rules', {{'AGLMFeq'}}, 'lambdas', 1e-4, 'noiseView', true")"
done
for s in "a 1:5" "b 6:10"; do set -- $s
  job D "aglmfnoise_COIL20_$1" "$(rx "aglmfnoise_COIL20_$1" "{{'COIL20'}}" "'rules', {{'AGLMF'}}, 'lambdas', 1e-4, 'seeds', $2, 'noiseView', true")"
done
job D aglmfeq_COIL20 "$(rx aglmfeq_COIL20 "{{'COIL20'}}" "'rules', {{'AGLMFeq'}}, 'lambdas', 1e-4")"
job D aglmfeqnoise_COIL20 "$(rx aglmfeqnoise_COIL20 "{{'COIL20'}}" "'rules', {{'AGLMFeq'}}, 'lambdas', 1e-4, 'noiseView', true")"

# --- queue S: NUS with the noise view first (the longest sparse jobs) ---
job S noise_v3_NUS "$(rx noise_v3_NUS "{{'NUS'}}" "'rules', $FIRST7, 'lambdas', $L5, 'hyper', $V3, 'noiseView', true")"
job S noise_v3_NUS_r "$(rx noise_v3_NUS_r "{{'NUS'}}" "'rules', $LAST6, 'lambdas', $L5, 'hyper', $V3, 'noiseView', true")"
job S noise_rn_NUS_a "$(rx noise_rn_NUS_a "{{'NUS'}}" "'lambdas', [0.0001 0.001 0.01 0.1], 'hyper', $RN, 'noiseView', true")"
job S noise_rn_NUS_b "$(rx noise_rn_NUS_b "{{'NUS'}}" "'lambdas', [1 10 100], 'hyper', $RN, 'noiseView', true")"
job S noise_sym_NUS_a "$(rx noise_sym_NUS_a "{{'NUS'}}" "'lambdas', 0.01, 'hyper', $SYM, 'noiseView', true")"
job S noise_sym_NUS_b "$(rx noise_sym_NUS_b "{{'NUS'}}" "'lambdas', 1, 'hyper', $SYM, 'noiseView', true")"

# --- queue S: the other affected settings with the noise view ---
for ds in COIL20 ORL NGs Yale 3sources; do
  job S "noise_v3_$ds" "$(rx "noise_v3_$ds" "{{'$ds'}}" "'lambdas', $L5, 'hyper', $V3, 'noiseView', true")"
  job S "noise_rn_$ds" "$(rx "noise_rn_$ds" "{{'$ds'}}" "'lambdas', [0.0001 0.001 0.01 0.1 1 10 100], 'hyper', $RN, 'noiseView', true")"
  job S "noise_sym_$ds" "$(rx "noise_sym_$ds" "{{'$ds'}}" "'lambdas', [0.01 1], 'hyper', $SYM, 'noiseView', true")"
done
for ds in ORL NGs Yale 3sources; do
  job S "aglmfnoise_$ds" "$(rx "aglmfnoise_$ds" "{{'$ds'}}" "'rules', {{'AGLMF'}}, 'lambdas', 1e-4, 'noiseView', true")"
done

# --- queue S: the affected clean settings ---
for ds in ORL NGs; do
  job S "v3_$ds" "$(rx "v3_$ds" "{{'$ds'}}" "'lambdas', $L5, 'hyper', $V3")$(rx "abl_v3_$ds" "{{'$ds'}}" "'lambdas', 10, 'hyper', $V3OFF")"
  job S "grid_$ds" "$(rx "grid_$ds" "{{'$ds'}}" "'lambdas', [0.01 0.1 1 10 100], 'hyper', $SYM")"
  job S "rn_$ds" "$(rx "rn_$ds" "{{'$ds'}}" "'lambdas', [0.0001 0.001 0.01 0.1 1 10 100], 'hyper', $RN")$(rx "abl_rn_$ds" "{{'$ds'}}" "'lambdas', 1, 'hyper', $RNOFF")"
  job S "lamchk_$ds" "$(rx "lamchk_$ds" "{{'$ds'}}" "'rules', $MAIN7, 'lambdas', [0.01 0.1], 'hyper', $V3")$(rx "aglmf_$ds" "{{'$ds'}}" "'rules', {{'AGLMF'}}, 'lambdas', 1e-4")"
done

# --- queue S: the temperature sweep of the affected settings (part c: small data sets, d: NUS) ---
# The data-set lists are variables: bash 3.2 (macOS) brace-expands a literal {{'a', 'b'}} inside
# nested command substitutions.
TSC="{{'NGs', 'ORL'}}"
TSN="{{'COIL20', 'ORL', 'NGs', 'Yale', '3sources'}}"
for spec in "Entropy tau" "Quadratic gamma" "Entmax15 tauEnt" "Hedge eta"; do set -- $spec
  for val in 0.01 0.03 0.1 0.3 1 3; do
    h="struct('target', 'rownorm', 'smoothing', 'shifted', 'viewScale', 'energy', '$2', $val)"
    job S "tsens_$1_$2$val" "$(rx "tsens_v3_$1_$2${val}_c" "$TSC" "'rules', {{'$1'}}, 'lambdas', 1, 'hyper', $h")$(rx "tsens_noise_v3_$1_$2${val}_c" "$TSN" "'rules', {{'$1'}}, 'lambdas', 1, 'hyper', $h, 'noiseView', true")$(rx "tsens_noise_v3_$1_$2${val}_d" "{{'NUS'}}" "'rules', {{'$1'}}, 'lambdas', 1, 'hyper', $h, 'noiseView', true")"
  done
done

# --- queue S: AGLMF-eq on the six smaller data sets, AWP, and the cap-300 check ---
for ds in ORL NGs BRCA Yale 3sources CESC; do
  job S "aglmfeq_$ds" "$(rx "aglmfeq_$ds" "{{'$ds'}}" "'rules', {{'AGLMFeq'}}, 'lambdas', 1e-4")$(rx "aglmfeqnoise_$ds" "{{'$ds'}}" "'rules', {{'AGLMFeq'}}, 'lambdas', 1e-4, 'noiseView', true")"
done
job S base_AWP_ws "try, run_baselines(struct('datasets', {{'NGs', 'ORL'}}, 'methods', {{'AWP'}}, 'tag', 'base_AWP_ws')); catch err, fprintf(2, 'FAILED base_AWP_ws: %s\\n', err.message); end"
for ds in COIL20 ORL BRCA NGs Yale 3sources CESC; do   # the sample of the first cap check
  job S "cap300_$ds" "$(rx "cap300_$ds" "{{'$ds'}}" "'rules', $CAP5, 'lambdas', [1 10], 'seeds', 1:3, 'hyper', $CAP")"
done

echo "round-2 reruns: $(ls "$J/S" | wc -l | tr -d ' ') jobs in queue S, $(ls "$J/D" | wc -l | tr -d ' ') in queue D; start $(date '+%d %b %H:%M')"
[ "${DRYRUN:-0}" = 1 ] && exit 0
ls "$J"/D/*.sh | xargs -n 1 -P "${PD:-4}" bash &
ls "$J"/S/*.sh | xargs -n 1 -P "${PS:-8}" bash &
wait
echo "round-2 reruns finished $(date '+%d %b %H:%M')"
grep -l FAILED results_rev1/logs/*.log 2>/dev/null | sed 's/^/FAILED in /'
