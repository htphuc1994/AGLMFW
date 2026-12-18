% Pipeline checks: (1) legacy mode reproduces the stored MATLAB results of the submission;
% (2) corrected mode decreases the joint objective for variational rules; (3) lambda matters.
% Run from the AGLMFW folder:  octave-cli -q tests/test_pipeline.m
here = fileparts(mfilename('fullpath'));
root = fullfile(here, '..');
addpath(root, fullfile(root, 'funs'), fullfile(root, 'utils'), fullfile(root, 'ClusteringMeasure'));
warning('off', 'all');
dataDir = fullfile(root, '..', 'datasets');
fails = 0;

% (1) Regression against stored submission results (Dirichlet, lambda = 1e-4)
expected = {'CESC', 0.6371, 0.4297; 'Yale', 0.7273, 0.7409; 'BRCA', 0.5226, 0.3128};
for d = 1:rows(expected)
  [fea, gt] = load_dataset(fullfile(dataDir, [expected{d, 1} '.mat']));
  res = AGLMF_main(NormalizeData(fea), numel(unique(gt)), 64, 'squaredeuclidean', gt, 1e-4);
  ok = abs(res(1, 7) - expected{d, 2}) < 5e-5 && abs(res(1, 4) - expected{d, 3}) < 5e-5;
  printf('legacy %-5s ACC %.4f (stored %.4f)  NMI %.4f (stored %.4f)  %s\n', expected{d, 1}, ...
         res(1, 7), expected{d, 2}, res(1, 4), expected{d, 3}, {'DIFFERS', 'MATCH'}{ok + 1});
  fails = fails + ~ok;
end

% (2) Corrected mode on CESC: monotone objective for the variational rules
[fea, gt] = load_dataset(fullfile(dataDir, 'CESC.mat'));
k = numel(unique(gt));
[Ss, F0] = prepare_views(NormalizeData(fea), k, struct('eigSolver', 'eig'));
for rule = {'Uniform', 'Entropy', 'Sparsemax', 'Quadratic', 'Entmax15', 'EntropyAdaptive'}
  opts = struct('k', k, 'weight', rule{1});
  [lab, info] = AGLMFW(Ss, F0, opts, 1);
  start = 2;
  if strcmp(rule{1}, 'EntropyAdaptive'), start = 11; end   % tau frozen after 10 iterations
  d = diff(info.obj(start:end));
  worstRise = max([0; d ./ abs(info.obj(start:end - 1))]);
  m = Clustering8Measure(gt, lab);
  printf('corrected %-15s iters %3d  max relative rise %.1e  ACC %.4f  (%.1fs)\n', rule{1}, ...
         info.iters, worstRise, m(7), info.time);
  fails = fails + (worstRise > 1e-9);
end

% (3) lambda sensitivity is no longer flat
accs = [];
for lam = [0.01 0.1 1 10 100]
  lab = AGLMFW(Ss, F0, struct('k', k, 'weight', 'Entropy'), lam);
  m = Clustering8Measure(gt, lab);
  accs(end + 1) = m(7);
end
printf('lambda in {0.01,0.1,1,10,100} -> ACC %s\n', mat2str(round(accs * 1e4) / 1e4));
if numel(unique(round(accs * 1e4))) == 1
  printf('lambda has no effect: CHECK FAILED\n'); fails = fails + 1;
end

if fails == 0, printf('ALL PIPELINE CHECKS PASSED\n'); else, printf('%d CHECK(S) FAILED\n', fails); end
