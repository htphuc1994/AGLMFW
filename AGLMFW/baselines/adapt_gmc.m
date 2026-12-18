function [labels, info] = adapt_gmc(fea, k, seed, p)
%ADAPT_GMC GMC: graph-based multi-view clustering (Wang, Yang and Liu, IEEE TKDE 2020).
%   Runs the authors' GMC.m (baselines_src/GMC) unchanged with their defaults: lambda = 1,
%   15 neighbours, their own per-sample z-scoring (normData = 1). GMC is deterministic. Its labels
%   are the connected components of the learned unified graph (graphconncomp, replaced in Octave
%   by baselines/shims/graphconncomp.m); when there are not exactly k components the partition is
%   evaluated as it is, as in the authors' code.
here = fileparts(mfilename('fullpath'));
base = fullfile(here, '..', '..', 'baselines_src', 'GMC');
src = {base, fullfile(base, 'funs'), fullfile(here, 'shims')};
addpath(src{:}); cleanup = onCleanup(@() rmpath(src{:}));
lambda = 1; if isfield(p, 'lambda'), lambda = p.lambda; end
X = cellfun(@(x) x', fea, 'UniformOutput', false);   % GMC takes d-by-n views
[y, ~, ~, ~, ~, ~] = GMC(X, k, lambda, 1);
labels = y(:);
info = struct('params', struct('lambda', lambda, 'neighbours', 15));
end
