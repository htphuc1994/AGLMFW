function run_baselines(cfg)
%RUN_BASELINES Competing multi-view clustering methods under the revision protocol.
%   run_baselines(cfg) runs each method on each data set for every seed and appends one row per
%   run to results_rev1/runs_<tag>.csv, in the same format as run_experiments.m, so the analysis
%   scripts read both. Fields of cfg (defaults in brackets):
%     datasets   cell of data set names [all nine]
%     methods    cell of method names, each with an adapter baselines/adapt_<name>.m [required]
%     seeds      random seeds [1:10]; the seed is set before each run (k-means and other random
%                initialisations)
%     params     struct of per-method parameter structs, e.g. params.AMGL = struct(...) [the
%                settings fixed in each adapter: the authors' defaults where they exist]
%     tag        experiment label [baselines]
%     outDir     output folder [<this folder>/results_rev1]
%
%   Adapter contract (baselines/adapt_<name>.m):
%     [labels, info] = adapt_<name>(fea, k, seed, params)
%   fea is a 1-by-V cell of n-by-d_v feature matrices as loaded (each adapter applies AGLMF's
%   per-sample standardisation, NormalizeData, except GMC, which applies its own), k the number of
%   clusters. info may carry
%   .weights (learned view weights), .iters and .params (the parameters used, for the CSV).
%   The third-party code is not part of this repository: baselines/fetch_baselines.sh downloads
%   it from the authors' repositories into ../baselines_src/.

root = fileparts(mfilename('fullpath'));
addpath(root, fullfile(root, 'funs'), fullfile(root, 'utils'), fullfile(root, 'ClusteringMeasure'), ...
        fullfile(root, 'baselines'));
if exist('OCTAVE_VERSION', 'builtin'), pkg load statistics; end   % kmeans, randsample
d.datasets = {'CESC', '3sources', 'Yale', 'BRCA', 'ORL', 'NGs', 'COIL20', 'Scene', 'NUS'};
d.methods = {};
d.seeds = 1:10;
d.params = struct();
d.tag = 'baselines';
d.outDir = fullfile(root, 'results_rev1');
f = fieldnames(d);
for i = 1:numel(f)
  if ~isfield(cfg, f{i}) || isempty(cfg.(f{i})), cfg.(f{i}) = d.(f{i}); end
end
if ischar(cfg.datasets), cfg.datasets = {cfg.datasets}; end
if ischar(cfg.methods), cfg.methods = {cfg.methods}; end
if isempty(cfg.methods), error('run_baselines:methods', 'Give at least one method.'); end
if ~exist(cfg.outDir, 'dir'), [~, ~] = mkdir(cfg.outDir); end

csvFile = fullfile(cfg.outDir, ['runs_' cfg.tag '.csv']);
if ~exist(csvFile, 'file')
  fid = fopen(csvFile, 'w');
  fprintf(fid, ['dataset,method,rule,lambda,seed,noiseView,hyper,ACC,NMI,Purity,Fscore,' ...
                'Precision,Recall,ARI,iters,time_s,alpha\n']);
  fclose(fid);
end
labelFile = fullfile(cfg.outDir, ['labels_' cfg.tag '.csv']);

for di = 1:numel(cfg.datasets)
  name = cfg.datasets{di};
  [fea, gt] = load_dataset(fullfile(root, '..', 'datasets', [name '.mat']));
  k = numel(unique(gt));
  for mi = 1:numel(cfg.methods)
    method = cfg.methods{mi};
    adapter = str2func(['adapt_' lower(method)]);
    p = struct();
    if isfield(cfg.params, method), p = cfg.params.(method); end
    for seed = cfg.seeds
      rand('seed', seed); randn('seed', seed); rng(seed);   % legacy and modern generators
      t0 = tic;
      [lab, info] = adapter(fea, k, seed, p);
      elapsed = toc(t0);
      lab = lab(:);
      m = Clustering8Measure(gt, lab);       % [F P R NMI ARI Entropy ACC Purity]
      it = NaN; if isfield(info, 'iters'), it = info.iters; end
      w = ''; if isfield(info, 'weights') && ~isempty(info.weights)
        w = strjoin(arrayfun(@(x) sprintf('%.4f', x), info.weights(:)', 'UniformOutput', false), ';');
      end
      ps = 'default'; if isfield(info, 'params'), ps = params_str(info.params); end
      fid = fopen(csvFile, 'a');
      fprintf(fid, '%s,%s,%s,%g,%d,%d,%s,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%g,%.3f,%s\n', ...
              name, method, '-', 0, seed, 0, ps, m(7), m(4), m(8), m(1), m(2), m(3), m(5), it, ...
              elapsed, w);
      fclose(fid);
      fid = fopen(labelFile, 'a');
      fprintf(fid, '%s,%s,%s,%g,%d,%d,%s,%s\n', name, method, '-', 0, seed, 0, ps, ...
              sprintf('%d;', lab'));
      fclose(fid);
      fprintf('%-9s %-10s seed=%-3d ACC=%.4f NMI=%.4f (%.1fs)\n', name, method, seed, m(7), m(4), elapsed);
    end
  end
end
end

function s = params_str(p)
% Parameters as "name=value;..." without commas, so the CSV stays parseable.
f = fieldnames(p);
if isempty(f), s = 'default'; return; end
parts = cell(1, numel(f));
for i = 1:numel(f)
  v = p.(f{i});
  if isnumeric(v) || islogical(v), v = strrep(mat2str(v, 4), ' ', '_'); end
  parts{i} = sprintf('%s=%s', f{i}, v);
end
s = strrep(strjoin(parts, ';'), ',', '_');
end
