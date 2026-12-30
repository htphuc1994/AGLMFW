function [labels, info] = adapt_awp(fea, k, seed, p)
%ADAPT_AWP AWP: multi-view clustering via adaptively weighted Procrustes (Nie, Tian and Li, KDD 2018).
%   Uses the authors' AWP.m (baselines_src/AWP) unchanged. AWP takes one spectral embedding per
%   view; we give it the embeddings AGLMFW starts from (the leading eigenvectors of each view's
%   normalised kNN graph, built by prepare_views.m) with the same seeded rotation, so the
%   comparison with AGLMFW is paired (on COIL20, whose leading eigenvalue is repeated, this second
%   decomposition gives another basis of the same space). AWP's weight on view v is proportional to
%   1/||Y - F_v R_v||.
src = fullfile(fileparts(mfilename('fullpath')), '..', '..', 'baselines_src', 'AWP');
addpath(src); cleanup = onCleanup(@() rmpath(src));
niter = 20; if isfield(p, 'NITER'), niter = p.NITER; end
persistent key F0
thiskey = sprintf('%d_%d_%d_%.12g', size(fea{1}, 1), numel(fea), k, sum(fea{1}(:)));
if ~strcmp(key, thiskey)              % the embeddings do not depend on the seed: compute once
  [~, F0] = prepare_views(NormalizeData(fea), k, struct('eigSolver', 'eig', 'signFix', true));
  key = thiskey;
end
Fs = rotate_warm_start(F0, seed);
[labels, pw] = AWP(Fs, struct('NITER', niter));
w = 1 ./ pw(:)';
info = struct('weights', w / sum(w), 'iters', niter, 'params', struct('NITER', niter));
end
