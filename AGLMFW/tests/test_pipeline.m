% Pipeline checks: (1) legacy mode reproduces the stored MATLAB results of the submission;
% (2) corrected mode decreases the joint objective for variational rules (default and symmetric
% models); (3) lambda matters; (4) below the threshold lambda_0 the graph update is idle.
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

% (2) Corrected mode on CESC: monotone objective for the variational rules, for the default
%     (revised) model and for the earlier symmetric-target model
[fea, gt] = load_dataset(fullfile(dataDir, 'CESC.mat'));
k = numel(unique(gt));
[Ss, F0] = prepare_views(NormalizeData(fea), k, struct('eigSolver', 'eig'));
models = {struct(), struct('target', 'symmetric', 'smoothing', 'standard', 'viewScale', 'none')};
modelNames = {'default', 'symmetric'};
for mi = 1:numel(models)
  for rule = {'Uniform', 'Entropy', 'Sparsemax', 'Quadratic', 'Entmax15', 'EntropyAdaptive'}
    opts = models{mi}; opts.k = k; opts.weight = rule{1};
    [lab, info] = AGLMFW(Ss, F0, opts, 1);
    start = 2;
    if strcmp(rule{1}, 'EntropyAdaptive'), start = 11; end   % tau frozen after 10 iterations
    d = diff(info.obj(start:end));
    worstRise = max([0; d ./ abs(info.obj(start:end - 1))]);
    m = Clustering8Measure(gt, lab);
    printf('%-9s %-15s iters %3d  max relative rise %.1e  ACC %.4f  (%.1fs)\n', modelNames{mi}, ...
           rule{1}, info.iters, worstRise, m(7), info.time);
    fails = fails + (worstRise > 1e-9);
  end
end
if ~strcmp(info.model.target, 'symmetric'), printf('info.model not recorded: CHECK FAILED\n'); fails = fails + 1; end
[~, info] = AGLMFW(Ss, F0, struct('k', k, 'weight', 'Uniform'), 1);
if ~(strcmp(info.model.target, 'rownorm') && strcmp(info.model.smoothing, 'shifted') && ...
     strcmp(info.model.viewScale, 'energy'))
  printf('default model is not rownorm/shifted/energy: CHECK FAILED\n'); fails = fails + 1;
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

% (4) Threshold for the graph update (default model): below lambda_0 (about 1 to 2.6 on our data)
%     the learned graph stays at the input graph and the loss scale cancels lambda, so every
%     lambda <= 1 gives the same partition
for rule = {'Entropy', 'Quadratic'}
  labs = {};
  for lam = [0.01 0.1 1]
    labs{end + 1} = AGLMFW(Ss, F0, struct('k', k, 'weight', rule{1}), lam);
  end
  same = isequal(labs{1}, labs{2}) && isequal(labs{2}, labs{3});
  printf('threshold %-9s lambda in {0.01,0.1,1} gives identical labels: %s\n', rule{1}, ...
         {'NO', 'yes'}{same + 1});
  fails = fails + ~same;
end

if fails == 0, printf('ALL PIPELINE CHECKS PASSED\n'); else, printf('%d CHECK(S) FAILED\n', fails); end
