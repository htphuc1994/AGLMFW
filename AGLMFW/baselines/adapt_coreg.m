function [labels, info] = adapt_coreg(fea, k, seed, p)
%ADAPT_COREG Co-regularised multi-view spectral clustering (Kumar, Rai and Daume III, NIPS 2011).
%   The authors' page is no longer online; we run CoReg_main.m from the MIT-licensed multi-view
%   clustering toolbox of Y. Liang (baselines_src/MVC_toolbox/CoReg), the centroid-based variant
%   with at most 30 iterations, on k-nearest-neighbour kernels. Parameters as in the toolbox's test.m:
%   10 neighbours, lambda = 0.1, squared Euclidean distance. Features are standardised per sample,
%   as for AGLMFW; the final k-means is seeded by the harness.
here = fileparts(mfilename('fullpath'));
tb = fullfile(here, '..', '..', 'baselines_src', 'MVC_toolbox');
src = {fullfile(tb, 'CoReg'), fullfile(tb, 'utils'), fullfile(here, 'shims')};
addpath(src{:}); cleanup = onCleanup(@() rmpath(src{:}));
knn = 10; if isfield(p, 'knn'), knn = p.knn; end
lambda = 0.1; if isfield(p, 'lambda'), lambda = p.lambda; end
labels = CoReg_main(NormalizeData(fea), k, knn, lambda, 'squaredeuclidean');
labels = labels(:);
info = struct('params', struct('knn', knn, 'lambda', lambda));
end
