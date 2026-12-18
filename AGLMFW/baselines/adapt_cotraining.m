function [labels, info] = adapt_cotraining(fea, k, seed, p)
%ADAPT_COTRAINING Co-trained multi-view spectral clustering (Kumar and Daume III, ICML 2011).
%   Uses the authors' MATLAB code (a copy in baselines_src/CoTraining: constructKernel, optSigma,
%   baseline_spectral_onkernel) and repeats the iterations of their spectral_cotraining.m, which
%   returns only the best NMI over iterations and views, chosen with the true labels. To stay
%   label-free, after the last iteration we run k-means on the concatenation of the views'
%   row-normalised leading eigenvectors. Settings from the authors' code and README: Gaussian
%   kernels with width equal to the median pairwise distance (optSigma), projev = 1.5 and
%   10 iterations. The labels passed to baseline_spectral_onkernel are a dummy vector: that
%   function also scores k-means runs against them, which we ignore. Features are standardised
%   per sample, as for AGLMFW; k-means is seeded by the harness.
here = fileparts(mfilename('fullpath'));
src = fullfile(here, '..', '..', 'baselines_src', 'CoTraining');
addpath(src); cleanup = onCleanup(@() rmpath(src));
projev = 1.5; if isfield(p, 'projev'), projev = p.projev; end
numiter = 10; if isfield(p, 'numiter'), numiter = p.numiter; end
persistent key Z
thiskey = sprintf('%d_%d_%g_%d_%.12g', size(fea{1}, 1), numel(fea), projev, numiter, sum(fea{1}(:)));
if ~strcmp(key, thiskey)              % everything before k-means is deterministic: compute once
X = NormalizeData(fea);
nv = numel(X); N = size(X{1}, 1);
dummy = mod((0:N - 1)', k) + 1;
K = cell(1, nv); U = cell(1, nv);
for v = 1:nv
  opt = struct('KernelType', 'Gaussian', 't', optSigma(X{v}), 'd', 4);
  K{v} = constructKernel(X{v}, X{v}, opt);
  U{v} = baseline_spectral_onkernel(K{v}, k, dummy, projev);
end
for it = 1:numiter
  Sall = zeros(N);
  for v = 1:nv, Sall = Sall + U{v} * U{v}'; end
  Unew = cell(1, nv);
  for v = 1:nv
    Y = K{v} * (Sall - U{v} * U{v}');
    Y = (Y + Y') / 2;
    Unew{v} = baseline_spectral_onkernel(Y, k, dummy, projev);
  end
  U = Unew;
end
Z = [];
for v = 1:nv
  T = U{v}(:, 1:k);
  nrm = sqrt(sum(T .^ 2, 2)); nrm(nrm == 0) = 1;
  Z = [Z, T ./ nrm];                                   %#ok<AGROW>
end
key = thiskey;
end
labels = kmeans(Z, k, 'Replicates', 10);
info = struct('iters', numiter, 'params', struct('projev', projev, 'numiter', numiter));
end
