function [labels, info] = adapt_amgl(fea, k, seed, p)
%ADAPT_AMGL AMGL: parameter-free auto-weighted multiple graph learning (Nie, Li and Li, IJCAI 2016).
%   Uses the authors' code in baselines_src/AMGL/AMGL_Clustering (constructW_PKN, myeig). Their
%   AMGL_Clustering.m builds its own ground truth (it assumes the samples are sorted into classes
%   of equal size) and returns scores only, so this adapter runs the same steps and returns the
%   labels: probabilistic kNN graphs (the authors' default of 5 neighbours), normalised Laplacians,
%   alternating updates of F and of the weights alpha_v = 1/(2 sqrt(tr(F' L_v F))) (at most 100
%   iterations, tolerance 1e-8, as in the authors' code), then k-means on F (seeded by the
%   harness). Features are standardised per sample, as for AGLMFW.
src = fullfile(fileparts(mfilename('fullpath')), '..', '..', 'baselines_src', 'AMGL', 'AMGL_Clustering');
addpath(src); cleanup = onCleanup(@() rmpath(src));
knn = 5; if isfield(p, 'knn'), knn = p.knn; end
persistent key F alpha iter
thiskey = sprintf('%d_%d_%d_%.12g', size(fea{1}, 1), numel(fea), knn, sum(fea{1}(:)));
if ~strcmp(key, thiskey)              % the graph and F do not depend on the seed: compute once
X = NormalizeData(fea);
V = numel(X); N = size(X{1}, 1);
L = cell(1, V);
for v = 1:V
  W = constructW_PKN(X{v}', knn);                 % the authors' code takes d-by-N data
  d = sum(W);
  T = diag(sqrt(1 ./ d));
  L{v} = eye(N) - T * W * T;
end
alpha = ones(1, V) / V;
obj = zeros(1, 100);
for iter = 1:100
  Ls = zeros(N);
  for v = 1:V, Ls = Ls + alpha(v) * L{v}; end
  [ev, ~] = myeig(Ls);
  F = ev(:, 1:k);
  tr = zeros(1, V);
  for v = 1:V, tr(v) = trace(F' * L{v} * F); end
  alpha = 1 ./ (2 * sqrt(tr));
  obj(iter) = sum(sqrt(tr));
  if iter > 2 && (obj(iter - 1) - obj(iter)) / obj(iter - 1) < 1e-8, break; end
end
key = thiskey;
end
labels = kmeans(F, k);
info = struct('weights', alpha / sum(alpha), 'iters', iter, 'params', struct('knn', knn));
end
