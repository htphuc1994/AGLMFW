function [res, info] = AGLMF_main(fea, numClust, knn0, metric, gt, r2Temp, opts)
%AGLMF_MAIN Build the views, run AGLMFW (or the original AGLMF), and score the result.
%   res = AGLMF_main(fea, numClust, knn0, metric, gt, lambda)          % as submitted (legacy)
%   [res, info] = AGLMF_main(fea, numClust, knn0, metric, gt, lambda, opts)
%
%   With six arguments (the call in run.m) the originally submitted implementation is used
%   (opts.legacy = true), so run.m keeps reproducing the submitted results. knn0 and metric are
%   unused, as in the submitted code (the graph uses 10 neighbours).
%
%   opts fields (in addition to those of AGLMFW.m):
%     method     'AGLMFW' (default) or 'AGLMF' (original AGLMF code of Yang et al., 2023)
%     seed       seeded random rotation of the warm start (default: none)
%     signFix, eigSolver, eigOrder, knnGraph   see prepare_views.m. By default the warm start
%                is the eigenvectors of the k largest eigenvalues (eigSolver 'eig', eigOrder
%                'algebraic'); the legacy call keeps svds, the k largest |eigenvalues|.
%   res(1,:) = [Fscore Precision Recall NMI ARI Entropy ACC Purity]

if nargin < 7 || isempty(opts)
  opts = struct('legacy', true);
end
opts.k = numClust;
if ~isfield(opts, 'method') || isempty(opts.method), opts.method = 'AGLMFW'; end
if ~isfield(opts, 'seed'), opts.seed = []; end

[Ss, F0] = prepare_views(fea, numClust, opts);
Fs = rotate_warm_start(F0, opts.seed);
if strcmpi(opts.method, 'AGLMF')
  [label, Tobj] = AGLMF(Ss, Fs, opts, r2Temp);
  info = struct('obj', Tobj(:));
else
  [label, info] = AGLMFW(Ss, Fs, opts, r2Temp);
end
res = zeros(2, 8);
res(1, :) = Clustering8Measure(gt, label);
end
