function threshold_lambda0()
%THRESHOLD_LAMBDA0 The threshold lambda_0 of Proposition 3.4, measured at the last iterate (Remark 3.3(iii)).
%   For each of the nine data sets and each of the 13 weighting rules, runs AGLMFW at lambda = 1
%   with seed 1, on the cached graphs and warm starts of the main experiment, with the defaults of
%   AGLMFW.m. At the last iterate it takes, for every view v, B = A_v - H F_v' (A_v the row-normalised
%   target, zero diagonal), the range rho_i of B over the edges of each row i, and
%   lambda_0^(v) = 1 / max_i rho_i.
%   Writes results_rev1/analysis/threshold/lambda0.csv (one row per data set, rule and view) and
%   report.txt (the range over views, rules and data sets).
%
%   From the AGLMFW folder, in Octave or MATLAB:  addpath('analysis'); threshold_lambda0
root = fileparts(fileparts(mfilename('fullpath')));
addpath(root, fullfile(root, 'funs'), fullfile(root, 'utils'), fullfile(root, 'ClusteringMeasure'));
datasets = {'3sources', 'BRCA', 'CESC', 'COIL20', 'NGs', 'NUS', 'ORL', 'Scene', 'Yale'};
rules = {'Uniform', 'InverseResidual', 'Entropy', 'EntropyAdaptive', 'Hedge', 'Power', ...
         'Dirichlet', 'Sparsemax', 'Quadratic', 'Tempered', 'EntropyAdam', 'UCB', 'Entmax15'};
lambda = 1; seed = 1;
out = fullfile(root, 'results_rev1', 'analysis', 'threshold');
if ~exist(out, 'dir'), mkdir(out); end
fid = fopen(fullfile(out, 'lambda0.csv'), 'w');
fprintf(fid, 'dataset,rule,view,lambda0,max_rho,iters\n');
allL0 = []; dsMin = zeros(1, numel(datasets));
for di = 1:numel(datasets)
  name = datasets{di};
  C = load(fullfile(root, 'results_rev1', 'cache', sprintf('%s_noise0.mat', name)));
  Ss = cellfun(@full, C.SsSparse, 'UniformOutput', false);
  k = numel(unique(C.gt));
  V = numel(Ss);
  A = cell(1, V); E = cell(1, V);
  for v = 1:V
    A{v} = Ss{v} - diag(diag(Ss{v}));
    E{v} = A{v} > 0;                                   % the edges of the graph step
    A{v} = A{v} ./ sum(A{v}, 2);                       % row-normalised target, as in AGLMFW.m
  end
  dsL0 = inf;
  for ri = 1:numel(rules)
    opts = struct('k', k, 'weight', rules{ri});
    [~, info] = AGLMFW(Ss, rotate_warm_start(C.F0, seed), opts, lambda);
    for v = 1:V
      B = A{v} - info.H * info.F{v}';
      Bmax = B; Bmax(~E{v}) = -inf;
      Bmin = B; Bmin(~E{v}) = inf;
      rho = max(Bmax, [], 2) - min(Bmin, [], 2);
      rho(~any(E{v}, 2)) = 0;                          % rows without edges
      l0 = 1 / max(rho);
      fprintf(fid, '%s,%s,%d,%.6f,%.6f,%d\n', name, rules{ri}, v, l0, max(rho), info.iters);
      allL0(end + 1) = l0; %#ok<AGROW>
      dsL0 = min(dsL0, l0);
    end
  end
  dsMin(di) = dsL0;
  fprintf('%s: smallest lambda_0 over rules and views %.3f\n', name, dsL0);
end
fclose(fid);
rep = fopen(fullfile(out, 'report.txt'), 'w');
fprintf(rep, ['lambda_0^(v) = 1 / max_i rho_i at the last iterate of AGLMFW, lambda = %g, seed %d, the 13 rules, ' ...
              'the nine data sets, every view (%d values): between %.2f and %.2f; below 1 in %d of them.\n'], ...
        lambda, seed, numel(allL0), min(allL0), max(allL0), sum(allL0 < 1));
fprintf(rep, 'smallest lambda_0 per data set (over rules and views):');
for di = 1:numel(datasets), fprintf(rep, ' %s %.2f', datasets{di}, dsMin(di)); end
fprintf(rep, '\n');
fclose(rep);
type(fullfile(out, 'report.txt'));
end
