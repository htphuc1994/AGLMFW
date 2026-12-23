function [labels, info] = adapt_lmvsc(fea, k, seed, p)
%ADAPT_LMVSC LMVSC: large-scale multi-view subspace clustering in linear time (Kang et al., AAAI 2020).
%   Runs the authors' lmv.m (baselines_src/LMVSC) unchanged, with anchors from their litekmeans
%   call as in runlmv.m (100 iterations, 10 replicates, fixed seed 5489 inside the authors' code, so
%   LMVSC is deterministic). LMVSC has no default parameters: runlmv.m sweeps 3 numbers of anchors
%   and 3 values of alpha and records every setting. To stay label-free we use 100 anchors (or
%   n - 1 if smaller), the largest of its anchor counts [ns 50 100], and alpha = 1, the middle of
%   its grid [0.01 1 100], on every data set. lmv.m reads the
%   labels only to count the clusters; we pass a vector with k distinct values instead. quadprog is
%   replaced in Octave by baselines/shims/quadprog.m (Octave's qp). Features are standardised per
%   sample, as for AGLMFW.
here = fileparts(mfilename('fullpath'));
src = {fullfile(here, '..', '..', 'baselines_src', 'LMVSC'), fullfile(here, 'shims')};
addpath(src{:}); cleanup = onCleanup(@() rmpath(src{:}));
X = NormalizeData(fea);
n = size(X{1}, 1);
m = 100; if isfield(p, 'anchors'), m = p.anchors; end
m = min(m, n - 1);
alpha = 1; if isfield(p, 'alpha'), alpha = p.alpha; end
H = cell(1, numel(X));
for i = 1:numel(X)
  rand('twister', 5489);                          % as in the authors' runlmv.m
  [~, H{i}] = litekmeans(X{i}, m, 'MaxIter', 100, 'Replicates', 10);
end
ycount = mod((0:n - 1)', k) + 1;                  % only its number of distinct values is used
[~, labels] = lmv(X, ycount, H, alpha);
labels = labels(:);
info = struct('params', struct('anchors', m, 'alpha', alpha));
end
