function noise_draw_cache(names, draw, outDir)
%NOISE_DRAW_CACHE Graphs and warm starts of the noise experiment with another draw of the noise view.
%   NOISE_DRAW_CACHE(names, draw, outDir) reads the stored caches results_rev1/cache/<name>_noise1.mat,
%   replaces the last view (the noise view drawn after rng(12345)) by the graph and warm start of a
%   100-dimensional Gaussian view drawn after rng(draw), and writes <outDir>/cache/<name>_noise1.mat.
%   run_experiments reads that file when it is called with noiseView = true and the same outDir. The
%   informative views keep their stored graphs and warm starts, so that only the noise differs.
%   With draw = 12345 the result equals the stored cache (on NGs, whose cache was built on another
%   day, the warm start of the noise view agrees up to 2e-14).
root = fileparts(mfilename('fullpath'));
addpath(root, fullfile(root, 'funs'), fullfile(root, 'utils'));
if ischar(names), names = {names}; end
cacheDir = fullfile(outDir, 'cache');
if ~exist(cacheDir, 'dir'), mkdir(cacheDir); end
for i = 1:numel(names)
  C = load(fullfile(root, 'results_rev1', 'cache', [names{i} '_noise1.mat']));
  SsSparse = C.SsSparse; F0 = C.F0; gt = C.gt;
  rng(draw);
  noise = randn(size(F0{1}, 1), 100);
  [S, F] = prepare_views(NormalizeData({noise}), numel(unique(gt)), ...
                         struct('eigSolver', 'eig', 'signFix', true));
  SsSparse{end} = sparse(S{1});
  F0{end} = F{1};
  save(fullfile(cacheDir, [names{i} '_noise1.mat']), 'SsSparse', 'F0', 'gt', '-v7');
end
end
