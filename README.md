# AGLMFW: one-step multi-view spectral clustering with automatic view weighting

Code and data for the manuscript *AGLMFW: One-Step Multi-View Spectral Clustering with Automatic
View Weighting from a Corrected View Loss* (under review).

AGLMFW extends AGLMF (Yang et al., 2023) by learning a weight for every view. The weights are
updated in closed form from the per-view losses by one of several rules (soft-min, sparsemax,
entmax, quadratic projection, Hedge, UCB and others). Cluster labels are read directly from the
non-negative consensus embedding H (one-step: no k-means).

## Requirements

- GNU Octave 8 or later (tested with Octave 11.3.0 and OpenBLAS 0.3.34 on macOS, Apple M4 Pro,
  48 GB RAM). The code is written to run in MATLAB R2016b or later too, but that is untested. No
  toolboxes are needed.
- Install Octave on macOS with `brew install octave`.
- For the statistics, tables and figures in `analysis/`: Python 3 with numpy, scipy, pandas,
  matplotlib and scikit-learn (we used Python 3.14.5, numpy 2.4.2, scipy 1.17.0, pandas 2.3.3,
  matplotlib 3.10.8 and scikit-learn 1.8.0).
- For the compared methods (`run_baselines.m`): the Octave statistics package
  (`octave-cli --eval "pkg install -forge datatypes; pkg install -forge statistics"`; we used
  statistics 2.1.4 and datatypes 1.6.3) and, for MFLVC, Python 3.12 with PyTorch in `.venv-mflvc`
  at the repository root (`python3.12 -m venv .venv-mflvc && .venv-mflvc/bin/pip install
  torch==2.16.0 numpy==2.5.5 scipy==1.18.1 scikit-learn==1.10.0`, the versions we used).

## Data

`datasets/` holds the nine benchmark datasets, each as a `.mat` file with a cell array of views
(`fea` or `X`) and labels (`gt` or `Y`). Labels are used for evaluation only.

| Dataset  | Samples | Views | Clusters | View dimensions |
|----------|--------:|------:|---------:|-----------------|
| 3Sources |     169 |     3 |        6 | 3560, 3631, 3068 |
| BRCA     |     398 |     4 |        4 | 2000, 2000, 278, 212 |
| CESC     |     124 |     4 |        3 | 2000, 2000, 311, 219 |
| COIL20   |    1440 |     3 |       20 | 1024, 3304, 6750 |
| NGs      |     500 |     3 |        5 | 2000, 2000, 2000 |
| NUS      |    2400 |     6 |       12 | 64, 144, 73, 128, 225, 500 |
| ORL      |     400 |     4 |       40 | 512, 59, 864, 254 |
| Scene    |    2688 |     4 |        8 | 512, 432, 256, 48 |
| Yale     |     165 |     3 |       15 | 4096, 3304, 6750 |

**Large-scale test set (ALOI-100).** 10,800 samples (100 objects of the Amsterdam Library of
Object Images, 108 images each), four views: similarity to 77 reference colours, 13 Haralick
texture features, a 4x4x4 HSB histogram and a 5x5x5 RGB histogram, each feature min-max scaled.
It is built from the ELKI feature files on Zenodo (doi:10.5281/zenodo.6355684, CC BY 4.0) and is
not stored in the repository:

```bash
mkdir -p datasets_large/aloi_elki && cd datasets_large/aloi_elki
for f in aloi-125d.csv.gz aloi-hsb-4x4x4.csv.gz aloi-haralick-1.csv.gz aloi-colorsim77.arff.gz; do
  curl -L -o "$f" "https://zenodo.org/api/records/6355684/files/$f/content"
done
cd ../.. && python3 -I AGLMFW/large_data/make_aloi100.py datasets_large/aloi_elki datasets/ALOI100.mat
```

Run it with `prep = 'sparse'` (sparse graphs, `prepare_views_large.m`): building the graphs and
warm starts takes about 40 s. One AGLMFW run takes 53 to 71 s when run alone (a median of 94 s
with seven runs in parallel) and needs 1.6 GB of memory.

## Quick start

Run everything from `AGLMFW/` (the code folder).

**Revision experiments** (corrected implementation, repeated runs). Results go to
`results_rev1/runs_<tag>.csv`, one row per run:

```matlab
% all nine datasets, all 13 rules, lambda = 1, seeds 1..10
run_experiments(struct('tag', 'main'))

% a smaller job
run_experiments(struct('datasets', {{'CESC', 'Yale'}}, 'rules', {{'Entropy', 'Entmax15'}}, ...
                       'lambdas', [0.1 1 10], 'seeds', 1:3, 'tag', 'demo'))

% original AGLMF code (Yang et al., 2023) under the same protocol
run_experiments(struct('rules', {{'AGLMF'}}, 'lambdas', 1e-4, 'tag', 'aglmf'))

% ablation: graph update switched off
run_experiments(struct('hyper', struct('updateGraph', false), 'tag', 'ablation_nograph'))

% robustness: a 100-dimensional pure-noise view appended as the last view
run_experiments(struct('noiseView', true, 'tag', 'noise'))

% the revised model is the default; the lambda grid of the revision
run_experiments(struct('lambdas', [1 3 10 30 100], 'tag', 'v3'))
```

**Reproduce earlier versions.** The revised model (row-normalised target, shifted smoothing,
per-view energy scaling) is the default. The earlier models are one option away:

```matlab
% first corrected model (symmetric target), as in the grid_ and noise_sym_ experiments
sym = struct('target', 'symmetric', 'smoothing', 'standard', 'viewScale', 'none');
run_experiments(struct('hyper', sym, 'lambdas', [0.01 0.1 1 10 100], 'tag', 'grid_demo'))

% row-normalised target only, as in the rn_ experiments
run_experiments(struct('hyper', struct('target', 'rownorm', 'smoothing', 'standard', ...
                                       'viewScale', 'none'), 'tag', 'rn_demo'))

% the code as submitted (regression checks; see tests/test_pipeline.m); name the rules: this mode has no
% Uniform or InverseResidual, and calls Entropy and Quadratic Entropy_soft_min and Lcurve
run_experiments(struct('datasets', {{'CESC'}}, 'rules', {{'Dirichlet'}}, 'lambdas', 1e-4, ...
                       'hyper', struct('legacy', true), 'tag', 'legacy_demo'))
```

The `hyper` column of every results CSV records the model used (`target`, `smoothing`,
`viewScale`), followed by any other overrides. Files of the first runs carry shorter strings:
`default` in `runs_grid_*` means `target=symmetric`, `smoothing=standard` and `viewScale=none`, the
default at that time, and `target=rownorm` or `target=symmetric` alone implies `smoothing=standard`
and `viewScale=none`.

From a shell: `octave-cli -q --eval "run_experiments(struct('tag','main'))"`.

**Full experiment batches** (shell scripts in the code folder; each runs several processes in
parallel, writes logs to `results_rev1/logs/`, and is best wrapped in `caffeinate -ims` on macOS
so the machine does not sleep). The scripts for the methods in Octave set `OMP_NUM_THREADS=1`, which
the Homebrew build of OpenBLAS used for the revision obeys (it ignores `OPENBLAS_NUM_THREADS`), so
each process uses one BLAS thread. Set it for single calls too: AWP recomputes its embeddings, and
with several threads its partitions can change on COIL20, NGs and ORL. All reported times are
wall-clock times.

| Script | Experiments (tags) |
|--------|--------------------|
| `run_all_parallel.sh` | first corrected model (symmetric target, set explicitly), lambda grid (`grid_<ds>`), original AGLMF (`aglmf_<ds>`) |
| `run_rownorm_experiments.sh` | row-normalised target only (set explicitly): grid, ablation, noise view (`rn_`, `abl_rn_`, `noise_rn_`) |
| `run_v3_experiments.sh` | revised model (the default): grid, ablation, noise view (`v3_`, `abl_v3_`, `noise_v3_`) |
| `run_symmetric_noise.sh` | symmetric target with the noise view (`noise_sym_`) |
| `run_aloi100.sh` | revised model on ALOI-100 with sparse graphs: the seven main-text rules, lambda in {1, 3, 10}, 10 seeds (`aloi100_<rule>`) |
| `run_aglmf_noise.sh`, `run_aglmf_noise_large.sh` | original AGLMF with the noise view (`aglmfnoise_`) |
| `run_temperature_sweep.sh` | revised model at lambda = 1, temperature of Entropy, Quadratic, Entmax15 and Hedge over {0.01, ..., 3}, clean and with the noise view (`tsens_v3_`, `tsens_noise_v3_`) |
| `run_baselines_all.sh` | the compared methods that run in Octave: AMGL, AWP, co-regularised and co-training spectral clustering and AASC with seeds 1-10; GMC and MVGL once, as they are deterministic, and LMVSC once, as its code fixes its random seed (`base_<method>`) |
| `run_mflvc_all.sh`, `run_mflvc_large.sh` | MFLVC in Python on the CPU, then scored by `baselines/score_labels.m` with the same metrics code (`base_MFLVC_<part>`) |
| `run_noise_draws.sh` | the noise-view experiment with five more draws of the noise view, `rng(12346)` to `rng(12350)`: revised model (13 rules, five lambdas) and original AGLMF, in `results_rev1/noise_draws/<draw>/`, logs included (`noise_v3_`, `aglmfnoise_`); move the stored folder of a draw out of `results_rev1/` before repeating it |
| `rerun_round2.sh` | after the switch of the warm start to the k largest eigenvalues: every experiment of the affected settings again (clean NGs and ORL; 3sources, COIL20, NGs, NUS, ORL and Yale with the noise view), AWP on NGs and ORL, the cap-300 check (`cap300_<ds>`), and AGLMF-eq on all nine datasets (`aglmfeq_<ds>`, `aglmfeqnoise_<ds>`) |

The dense original AGLMF needs about 1 GB per process on NUS and Scene and 30 to 55 minutes per
run, so `run_aglmf_noise_large.sh` runs at most four such processes at a time. `run_noise_draws.sh`
uses `AGLMF_vec.m` instead, the same code with its loop over the rows of each graph vectorised. It gave the
partitions and iteration counts of `AGLMF.m` on all 90 stored runs with the noise view, about 4 to 8 times
faster and on NUS and Scene more than 10 times.

Four sets of stored runs that the manuscript uses have no script: the main-text rules at
lambda = 0.01 and 0.1, LMVSC on ALOI-100, the four runs of AGLMFW on ALOI-100 that give its run
time when run alone, and AGLMFW with another SVD driver, on CESC and on 3sources in one draw of the
noise view (see Determinism and seeds):

```matlab
% once per dataset
run_experiments(struct('datasets', {{'CESC'}}, 'lambdas', [0.01 0.1], 'tag', 'lamchk_CESC', 'rules', ...
    {{'Uniform', 'InverseResidual', 'Entropy', 'Quadratic', 'Sparsemax', 'Entmax15', 'Hedge'}}))

run_baselines(struct('datasets', {{'ALOI100'}}, 'methods', {{'LMVSC'}}, 'seeds', 1, ...
                     'tag', 'base_aloi100_LMVSC'))

run_experiments(struct('datasets', {{'ALOI100'}}, 'rules', {{'Uniform', 'Entropy'}}, ...
                       'lambdas', [1 10], 'seeds', 1, 'prep', 'sparse', 'tag', 'aloi100_timing'))

svd_driver('gejsv')
run_experiments(struct('datasets', {{'CESC'}}, 'lambdas', [1 3 10 30 100], 'tag', 'gejsv_CESC'))
run_experiments(struct('datasets', {{'CESC'}}, 'lambdas', [1 3 10 30 100], 'noiseView', true, ...
                       'tag', 'noise_gejsv_CESC'))
for draw = 12346:12350   % the further draws of the noise view
  out = sprintf('results_rev1/noise_draws/%d', draw);
  noise_draw_cache('CESC', draw, out)
  run_experiments(struct('datasets', {{'CESC'}}, 'lambdas', [1 3 10 30 100], 'noiseView', true, ...
                         'tag', 'noise_gejsv_CESC', 'outDir', out))
end
out = 'results_rev1/noise_draws/12347';
noise_draw_cache('3sources', 12347, out)
run_experiments(struct('datasets', {{'3sources'}}, 'lambdas', [1 3 10 30 100], 'noiseView', true, ...
                       'tag', 'noise_gejsv_3sources', 'outDir', out))
svd_driver('gesvd')   % back to the default
```

**Before rerunning an experiment,** move its stored files (for example `runs_v3_*.csv` and
`labels_v3_*.csv`) out of `results_rev1/`. The scripts append to the stored file of the same tag, and
the analysis keeps the first row of a repeated configuration, so a rerun on top of the stored files
leaves every table unchanged (the analysis warns when two such rows differ in accuracy). Keep
`results_rev1/cache/`: it holds the graphs and warm starts that were used (see Determinism and
seeds).

**Compared methods.** Their code is not redistributed here, because most of it carries no
licence. `bash baselines/fetch_baselines.sh` downloads it from the public repositories, at the
commits we ran, into `baselines_src/` at the repository root. Each method that runs in Octave has an adapter,
`baselines/adapt_<name>.m`, that applies AGLMF's per-sample standardisation (GMC applies its own)
and the method's settings; MFLVC runs in Python (`baselines/run_mflvc.py`) on min-max scaled
views, as in its authors' data loaders. `baselines/shims/` supplies four MATLAB functions that
Octave lacks. `run_baselines.m` writes the same CSV format as
`run_experiments.m`, so the analysis scripts read both:

```matlab
run_baselines(struct('datasets', {{'CESC'}}, 'methods', {{'AMGL', 'GMC'}}, 'seeds', 1:10, ...
                     'tag', 'base_demo'))
```

**Analysis** (Python, from the code folder; outputs in `results_rev1/analysis/`). Each command reads
the files `runs_<prefix>_*.csv` (and `labels_<prefix>_*.csv`) of `results_rev1/`, so the stored runs
are analysed, not the `runs_<tag>.csv` of the examples above; to analyse runs of your own, give them
tags of the form `<prefix>_<name>` with a prefix that the stored results do not use (for example
`'tag', 'mine_all'` and then `--prefix mine`):

```sh
python3 analysis/select_and_test.py --prefix v3                  # label-free selection, tests
python3 analysis/select_and_test.py --prefix noise_v3 --baseline aglmfnoise
python3 analysis/noise_and_ablation.py --prefix v3              # noise-view weights, ablation
python3 analysis/select_and_test.py --prefix grid               # the two earlier model versions,
python3 analysis/select_and_test.py --prefix rn                 # clean and with the noise view,
python3 analysis/select_and_test.py --prefix noise_sym --baseline aglmfnoise    # for the next line
python3 analysis/select_and_test.py --prefix noise_rn --baseline aglmfnoise
python3 analysis/compare_versions.py                            # model versions side by side
python3 analysis/noise_and_ablation.py --prefix rn              # row-normalised target only: noise view, ablation
python3 analysis/temperature_sensitivity.py                     # temperature sweep
python3 analysis/convergence.py --prefix v3                     # monotone descent, iterations
python3 analysis/stability.py                                   # stability of the partitions
python3 analysis/select_and_test.py --prefix aloi100            # ALOI-100
python3 analysis/noise_influence.py                             # noise view's weight in the update of H
python3 analysis/noise_draws.py                                 # five more draws of the noise view, SVD driver gejsv
python3 analysis/observations_figure.py                         # the three observations (Fig. 1)
python3 analysis/spectral_figure.py                             # spectral clustering (Fig. 2)
python3 analysis/overview_figure.py                             # AGLMF and the overview figure (Figs. 3 and 4)
python3 analysis/comparison_figure.py                           # AGLMFW against AGLMF (Fig. 5)
python3 analysis/make_tables.py --out <manuscript>/tables --figures <manuscript>/figures/rev1
python3 analysis/supplementary_numbers.py                       # numbers quoted in the text
octave-cli -q --eval "addpath('analysis'); threshold_lambda0"   # threshold of the graph update
```

The partitions (`labels_*.csv`) and the seed-1 traces (`trace/`) that `run_experiments.m` writes are
not in the repository, because of their size. On a fresh clone, `select_and_test.py`,
`stability.py`, `convergence.py` and `supplementary_numbers.py` therefore need the experiments to be
repeated first, and `temperature_sensitivity.py` keeps its stored report. What all of them wrote for
the manuscript is in `results_rev1/analysis/`, and `make_tables.py` needs no more than that. For the
further draws of the noise view, the outputs of `select_and_test.py` and the energies of the graphs
(`energy.csv`) are in `results_rev1/noise_draws/<draw>/analysis/`, so `noise_draws.py` runs on a fresh clone.

`select_and_test.py` chooses each dataset's configuration without labels, by the normalised cut
of its partitions on the average input graph, and reports paired Wilcoxon tests against the
original AGLMF over seeds and Friedman tests with Nemenyi and Holm post-hoc procedures.
`paired_test.py` holds the Wilcoxon test: where differences are zero or tie, it enumerates all sign
patterns instead of using the null distribution for untied data.
`temperature_sensitivity.py` reports accuracy, weight entropy and the noise view's weight against
each rule's temperature, and the accuracy when the temperature is also chosen by the normalised cut;
it plots the accuracy against the temperature (Fig. 6) and against the sharpness of the weights (Fig. 7).
`convergence.py` checks from the saved traces that the objective never rises for the variational
rules, reports iteration counts, and plots objective decreases and weight trajectories.
`stability.py` measures how much the partitions change between seeds and when the noise view is
appended, and how evenly the weights are spread. `noise_influence.py` rebuilds each view's energy
`c_v = ||A_v||_F^2` from the cached graphs and reports the noise view's weight in the update of H,
`w_v ~ alpha_v / c_v`, which can differ from its weight `alpha_v`. `make_tables.py` writes every
results table of the manuscript as a LaTeX fragment from the per-run CSVs and the outputs above,
and copies the nine figures; Figs. 1 and 5 to 9 come as one file per panel, which the
manuscript sets side by side with LaTeX sub-captions. `observations_figure.py` draws the first, a
sketch of how related methods weight their views, `spectral_figure.py` the second, a sketch of
spectral clustering, and `overview_figure.py` the third and fourth: AGLMF, and a diagram of the
method in the same layout that marks where each of the five contributions acts, so that the two
can be compared box by box; none of them holds data. The four sketches take their colours from
matplotlib's "hot" map, like the plots. `comparison_figure.py` draws the fifth, the accuracy of
AGLMFW minus that of the original AGLMF on each dataset, from the differences and p-values that
`select_and_test.py` wrote and that the table of the same comparison (`tab_main.tex`) uses.
`supplementary_numbers.py` computes most of the numbers that the text quotes but no table shows: the
ranks with one configuration fixed in advance, the label-free choice restricted to the rules with
a descent guarantee, run-time totals, and how often small values of lambda change the partition
(the runs tagged `lamchk_*` repeat the main-text rules at lambda 0.01 and 0.1).

**Tests**

```sh
octave-cli -q tests/test_weights.m      # weighting rules and the graph solver
octave-cli -q tests/test_pipeline.m     # legacy regression, objective descent, lambda effect
octave-cli -q tests/test_warm_start.m   # warm start: largest eigenvalues by default, svds only for legacy
octave-cli -q tests/test_graph_ties.m   # tied neighbours get no edge, except in the submitted version
```

**Reproduce the submitted version.** `run` (`run.m`) calls `AGLMF_main` with six arguments, which
selects the originally submitted implementation (`opts.legacy = true`) and writes to `Res/` and
`maxRes/`. With the eigenvector sign convention it reproduces the stored results exactly (checked
on CESC, Yale and BRCA in `tests/test_pipeline.m`).

## Method options (`AGLMFW.m`)

`[labels, info] = AGLMFW(Ss, Fs, opts, lambda)`. The per-view losses are divided by a scale fixed at
the first iteration, so the rule hyperparameters mean the same thing on every dataset.

| Rule (`opts.weight`) | Type | Hyperparameters (default) |
|----------------------|------|---------------------------|
| `Uniform`            | variational (fixed) | none |
| `InverseResidual`    | heuristic, AGLMF's rule | none |
| `Entropy` (soft-min) | variational, Shannon entropy | `tau` (0.1) |
| `EntropyAdaptive`    | variational, entropy-targeted | `Htarget` (0.5 log V), `adaptIters` (10) |
| `Sparsemax`          | variational, squared l2 | none |
| `Quadratic` (`Lcurve`) | variational, squared l2 | `gamma` (0.05) |
| `Entmax15`           | variational, Tsallis 1.5 | `tauEnt` (1) |
| `Dirichlet`          | heuristic (soft-min plus offset) | `tau` (0.1), `beta` (0.02) |
| `Power`              | heuristic | `p` (1) |
| `Tempered`           | heuristic (inverse loss) | `T` (2) |
| `Hedge`              | online | `eta` (0.5) |
| `EntropyAdam`        | online | `tau` (0.1), `admBeta` (0.9) |
| `UCB`                | online | `c` (1) |

Other options:

| Option | Default | Meaning |
|--------|---------|---------|
| `sparseGraph` | true | learn each graph on the edges of its kNN input graph (linear in n); false gives the dense reference implementation |
| `updateGraph` | true | false keeps the input graphs fixed (ablation) |
| `target` | `'rownorm'` | l1 fidelity target: the row-normalised kNN graph, whose rows lie on the simplex like those of the learned graph; `'symmetric'` uses the symmetrically normalised graph as given (earlier model) |
| `smoothing` | `'shifted'` | smoothed l1, sqrt(x^2 + eps^2) - eps, so that unchanged entries cost nothing; `'standard'` omits the shift (earlier model) |
| `viewScale` | `'energy'` | each view's loss is divided by the squared Frobenius norm of its target graph, so the weights compare how well the shared embedding explains each view; `'none'` compares raw losses (earlier model) |
| `maxIter`, `tol`, `epsIRLS` | 100, 1e-6, 1e-6 | stopping rule and l1 smoothing |
| `legacy` | false | the originally submitted implementation |

With `legacy = false`, the joint objective `info.obj` did not rise in any recorded trace of uniform
weights and the `Entropy`, `Quadratic`, `Sparsemax` and `Entmax15` rules, in every model version
and with the graphs fixed; the manuscript's descent guarantee covers these rules and assumes exact
block updates. `legacy = true` has no such guarantee, and its objective can rise. With the default
(row-normalised) target, the graph update barely moves the input graph until lambda exceeds a
data-dependent threshold (1.05 to 2.55 on the nine datasets, measured at the last iterate). For
the seven rules of the manuscript's main text, the runs at lambda = 0.01 and 0.1 (1,260 in all)
gave the same partitions as at lambda = 1; switching the update off at lambda = 1 changed 3 of
the 1,170 partitions of the 13 rules (on NUS). `info.model` reports the target, smoothing and view
scaling used.

## Determinism and seeds

- Graphs: probabilistic 10-nearest-neighbour graphs on per-sample z-scored features, with
  symmetric normalisation (`prepare_views.m`). A neighbour that ties with the eleventh has weight
  zero, so it is not an edge. Until 30 December 2026, rounding error left such pairs weights of about
  1e-15 (288 entries, in two views of NGs), which the graph update could then raise for lambda >= 3.
  They are now set to zero, and every NGs experiment of the manuscript that uses these graphs was run
  again; the earlier results are in `results_rev1/superseded_ngs_ties/`.
- Warm start: the eigenvectors of the k largest eigenvalues from a full eigendecomposition
  (`spectral_warm_start.m`), with the largest-magnitude entry of each eigenvector made positive.
  Eigenvectors are only defined up to sign, and the result depends on the sign. Where an eigenvalue
  is repeated they are only defined up to a rotation: this holds for the eigenvalue 1 of the three
  COIL20 graphs, of view 3 of NGs and of view 2 of ALOI-100, which are disconnected. A new
  eigendecomposition can therefore give other partitions there, so `results_rev1/cache/` holds the
  graphs and warm starts that were used, and `run_experiments.m` reads them. (AWP computes its own
  embeddings, on COIL20 in another basis.) Until December 2026
  the warm start took the k largest **absolute** eigenvalues, as `svds` does in AGLMF's code. That
  differs for one view of NGs, two of ORL and the appended noise view of five datasets. Those
  settings were rerun (`rerun_round2.sh`); their earlier results are in
  `results_rev1/superseded_magnitude_warmstart/`, whose README explains the change.
  `prepare_views.m` uses this warm start by default (`eigSolver = 'eig'`, `eigOrder = 'algebraic'`).
  Only the legacy call of `run.m` (`opts.legacy = true`) defaults to `svds`, as submitted; `svds`
  ranks by magnitude, so asking it for `eigOrder = 'algebraic'` is an error
  (`tests/test_warm_start.m`).
- SVD routine: on CESC, the first H-update leaves a column of H at zero for seeds 2 and 3 of AGLMF
  and AGLMF-eq (AGLMF in draw 12347 of the noise view: also 10), and for seeds 2, 3, 8 and 10 of AGLMFW
  (with the noise view 2, 3 and 10, but only 2 and 3 in draws 12346 and 12348), whatever the rule and
  lambda. In draw 12347 this also happens on 3sources, for seed 3 of AGLMFW. The F-update then has no
  unique solution, and the result depends on the SVD routine: `svds` (AGLMF, AGLMF-eq) keeps that
  cluster empty, while `svd` (AGLMFW) fills the column of F with a unit vector orthogonal to the others.
  The stored results use Octave's default driver, `gesvd`. `gesdd` gives the same partitions on CESC in
  all configurations and draws, whereas `svd_driver('gejsv')` lowers the mean ACC of AGLMFW there from
  0.768 to 0.737 on clean data and from 0.740 to 0.715 with the noise view of the manuscript's tables.
  AGLMFW is then significantly less accurate there than AGLMF on clean data (p = 0.049), and no longer
  significantly more accurate than AWP and co-regularised spectral clustering (p = 0.14 and 0.34) or,
  with the noise view, than AGLMF (p = 0.13); the configuration chosen on CESC and the outcome of every
  test across datasets stay the same for clean data and for that draw. In the further draws of the noise
  view, AGLMFW then has the best average rank in three instead of five and ranks significantly above
  AGLMF in two instead of three (12347 and 12350); on the accuracies averaged over the draws, both still
  hold (`results_rev1/analysis/noise_draws/gejsv.csv` and `report.txt` there). The runs of all 65
  configurations with that driver are in `runs_gejsv_CESC.csv` and `runs_noise_gejsv_CESC.csv`, and for
  the further draws under the latter name, and as `runs_noise_gejsv_3sources.csv` for draw 12347, in the
  folder of each draw. On the other datasets, every run that enters the tests of the further draws gives
  the same partition with `gejsv` as with `gesvd`; these runs are not stored. Repeated runs on the same
  computer with the versions listed above are identical. On another computer, rounding can change
  partitions where a step has no unique solution, because of an empty cluster or, for AWP on COIL20 and
  NGs, a repeated eigenvalue: seed 2 of AGLMFW on CESC (for the chosen configuration, mean ACC 0.769
  instead of 0.768 on clean data, and 0.727 instead of 0.740 with the noise view), and up to about 40% of
  the runs of AWP (on 3sources, CESC, COIL20, NGs, ORL and Yale, where its mean ACC can move by up to
  about three points; its place in the tests does not change).
- Noise view: drawn once per dataset after `rng(12345)`. For the further draws, `noise_draw_cache.m`
  replaces its graph and warm start in a copy of the stored cache, in the folder of the draw, and keeps
  those of the informative views, so that the draws differ only in the noise. The copies are not in the
  repository; without them `run_experiments` draws `rng(12345)` again.
- Seeds: `rotate_warm_start.m` applies a seeded random orthogonal rotation to each view's warm
  start. The same seed gives the same rotation for every rule, so comparisons are paired.

## Changes from the submitted implementation

The corrected implementation (default) fixes these issues of the submitted code, which is kept as
`opts.legacy = true`:

1. Graph update (paper Eq. 32): the reweighting vector is now per row and per view (it was shared
   across rows); the quadratic term is `diag(u) + lambda*I` (lambda/2 was added to one entry
   only); the target is `H*F'` (it was `F*H'`). Self-loops are excluded. All rows are solved at
   once (`funs/simplex_rows.m`).
2. Loss: entrywise l1 norm with lambda on the factorisation term, as in the paper (the code used
   the induced matrix 1-norm and no lambda).
3. Entropy-targeted soft-min: the temperature is found by bisection (the Newton derivative was
   identically zero).
4. Quadratic (L-curve) rule: weights decrease with the loss (the sign was reversed), using an exact
   simplex projection.
5. Exact Procrustes update via a thin SVD, deterministic warm starts, and losses normalised by a
   fixed scale.
6. Sparse model: the learned graphs are restricted to the edges of the kNN input graphs, which
   makes each iteration linear in the number of samples (in the stored timings about 30 to 55 times
   faster per iteration than the dense model on COIL20 and Scene, three times on BRCA, and no gain on
   3Sources, CESC and Yale).

7. Revised model (the default since the revision): the row-normalised target, the shifted
   smoothing and per-view energy scaling (`target`, `smoothing`, `viewScale`; see Method options).
   Without them each view's loss is dominated by properties of its graph (the row sums of the
   symmetrically normalised graph, and the graph's energy) rather than by how well the shared
   embedding explains the view, which can give a pure-noise view the largest weight.

The released AGLMF code (`AGLMF.m`, unchanged here and identical to its authors' release) departs
from the equations of its paper in five places (see the manuscript's appendix on the compared methods): it divides the
weighted consensus by the number of views a second time; it fits the graph to the rows of `F*H'`
instead of `H*F'`; it adds lambda/2 to one entry of the quadratic term instead of lambda to every
entry; it shares the reweighting vector of each row across the views; and it monitors an objective
with the induced matrix 1-norm and no lambda, stopping at a relative change of 1e-8 or after 60
iterations (after one pass of the updates before its loop). `AGLMF_eq.m` is that code brought into
line with the equations, as an implementation-matched control. It keeps AGLMF's dense graphs,
lambda = 1e-4 and inverse-residual weights, and it stops at a relative change of 1e-8 of the
corrected objective or after 100 iterations. Its rule name in `run_experiments` is `'AGLMFeq'`,
and its method in the CSV is `AGLMF-eq`.

## Folder structure

```
AGLMFW/            code (entry points: run_experiments.m, AGLMFW.m, AGLMF_main.m, run.m)
  funs/            solvers and weighting rules (simplex_rows.m, view_weights.m, ...)
  utils/           data loading and normalisation
  ClusteringMeasure/  ACC, NMI, purity, F-score, precision, recall, ARI (funs/ClusteringMeasure.m and
                   utils/getFourMetrics.m are legacy files of the original release, with another NMI
                   normalisation; they produce no reported number)
  tests/           unit and pipeline tests
  analysis/        Python: label-free selection, statistical tests, robustness, ablation, temperature,
                   convergence, stability and the manuscript's tables
  baselines/       adapters for the compared methods, Octave shims, fetch and MFLVC scripts
  large_data/      builds ALOI-100 from the ELKI feature files
  *.sh             experiment batches (see Quick start)
  results_rev1/    revision results (CSV per experiment, cached graphs and warm starts, analysis outputs;
                   the scripts also write partitions, traces and logs here, which are not in the repository)
    noise_draws/   the noise-view experiment with five more draws of the noise view, one folder per draw
    superseded_magnitude_warmstart/  earlier results of the settings rerun after the warm-start change
    superseded_ngs_ties/  earlier NGs results, from graphs with edges of weight about 1e-15
  Res/, maxRes/    results of the submitted version
datasets/          the nine benchmark datasets
baselines_src/     code of the compared methods (fetched by baselines/fetch_baselines.sh; not in the repository)
```
