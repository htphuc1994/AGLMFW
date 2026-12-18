function [labels, info] = adapt_aasc(fea, k, seed, p)
%ADAPT_AASC AASC: affinity aggregation for spectral clustering (Huang, Chuang and Chen, CVPR 2012).
%   No author-hosted code survives; we run AASC_main.m from the MIT-licensed multi-view clustering
%   toolbox of Y. Liang (baselines_src/MVC_toolbox/AASC), with the toolbox's test.m settings:
%   10 neighbours and squared Euclidean distance. Features are standardised per sample, as for
%   AGLMFW; the final k-means is seeded by the harness. The compiled mink_new routine is replaced
%   in Octave by baselines/shims/mink_new.m.
here = fileparts(mfilename('fullpath'));
tb = fullfile(here, '..', '..', 'baselines_src', 'MVC_toolbox');
src = {fullfile(tb, 'AASC'), fullfile(tb, 'utils'), fullfile(here, 'shims')};
addpath(src{:}); cleanup = onCleanup(@() rmpath(src{:}));
knn = 10; if isfield(p, 'knn'), knn = p.knn; end
labels = AASC_main(NormalizeData(fea), k, knn, 'squaredeuclidean');
labels = labels(:);
info = struct('params', struct('knn', knn));
end
