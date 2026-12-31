function run_experiments(cfg)
%RUN_EXPERIMENTS Revision experiments: datasets x rules x lambda x seeds, one CSV row per run.
%   run_experiments(cfg) with any of these fields (defaults in brackets):
%     datasets   cell of dataset names [all nine]
%     rules      cell of weighting rules [all 13], or {'AGLMF'} for the original AGLMF code (or
%                {'AGLMFvec'}, the same code with its row loop vectorised, for the same results in
%                less time), or {'AGLMFeq'} for AGLMF_eq.m, AGLMF with its released code brought into
%                line with the equations of its paper (method 'AGLMF-eq' in the CSV)
%     lambdas    lambda values [1]
%     seeds      seeds of the warm-start rotation [1:10]
%     hyper      struct of AGLMFW option overrides, e.g. struct('tau', 0.05, 'updateGraph', false);
%                the hyper column of the CSV records the model used (target, smoothing, viewScale)
%                followed by these overrides
%     tag        experiment label; results go to results_rev1/runs_<tag>.csv ['main']
%     outDir     output folder [<this folder>/results_rev1]
%     noiseView  append a pure-noise view (robustness experiment) [false]
%     prep       graph construction: 'dense' (prepare_views.m) or 'sparse' (prepare_views_large.m,
%                same graphs without n-by-n matrices, for large data such as ALOI100) ['dense']
%
%   Never writes to Res/ or maxRes/ (results of the submitted version).
%   Example (Octave or MATLAB, from this folder):
%     run_experiments(struct('datasets', {{'CESC'}}, 'lambdas', [0.1 1 10], 'seeds', 1:3, ...
%                            'tag', 'demo'))

root = fileparts(mfilename('fullpath'));
addpath(root, fullfile(root, 'funs'), fullfile(root, 'utils'), fullfile(root, 'ClusteringMeasure'));
if nargin < 1, cfg = struct(); end
d.datasets = {'CESC', '3sources', 'Yale', 'BRCA', 'ORL', 'NGs', 'COIL20', 'Scene', 'NUS'};
d.rules = {'Uniform', 'InverseResidual', 'Entropy', 'EntropyAdaptive', 'Hedge', 'Power', ...
           'Dirichlet', 'Sparsemax', 'Quadratic', 'Tempered', 'EntropyAdam', 'UCB', 'Entmax15'};
d.lambdas = 1;
d.seeds = 1:10;
d.hyper = struct();
d.tag = 'main';
d.outDir = fullfile(root, 'results_rev1');
d.noiseView = false;
d.prep = 'dense';
f = fieldnames(d);
for i = 1:numel(f)
  if ~isfield(cfg, f{i}) || isempty(cfg.(f{i})), cfg.(f{i}) = d.(f{i}); end
end
if ischar(cfg.datasets), cfg.datasets = {cfg.datasets}; end
if ischar(cfg.rules), cfg.rules = {cfg.rules}; end
ensure_dir(cfg.outDir); ensure_dir(fullfile(cfg.outDir, 'cache')); ensure_dir(fullfile(cfg.outDir, 'trace'));

csvFile = fullfile(cfg.outDir, ['runs_' cfg.tag '.csv']);
if ~exist(csvFile, 'file')
  fid = fopen(csvFile, 'w');
  fprintf(fid, ['dataset,method,rule,lambda,seed,noiseView,hyper,ACC,NMI,Purity,Fscore,' ...
                'Precision,Recall,ARI,iters,time_s,alpha\n']);
  fclose(fid);
end
hyperStr = struct_to_str(cfg.hyper);
labelFile = fullfile(cfg.outDir, ['labels_' cfg.tag '.csv']);

for di = 1:numel(cfg.datasets)
  name = cfg.datasets{di};
  [Ss, F0, gt] = cached_views(root, cfg, name);
  k = numel(unique(gt));
  for ri = 1:numel(cfg.rules)
    rule = cfg.rules{ri};
    for lam = cfg.lambdas
      for seed = cfg.seeds
        Fs = rotate_warm_start(F0, seed);
        t0 = tic;
        if any(strcmpi(rule, {'AGLMF', 'AGLMFvec'}))
          method = 'AGLMF';
          solver = @AGLMF;
          if strcmpi(rule, 'AGLMFvec'), solver = @AGLMF_vec; end    % same results, vectorised
          [lab, Tobj] = solver(Ss, Fs, struct('k', k), lam);
          info = struct('iters', numel(Tobj), 'alpha', NaN(1, numel(Ss)), 'obj', Tobj(:));
        elseif strcmpi(rule, 'AGLMFeq')               % AGLMF as its equations state it
          method = 'AGLMF-eq';
          [lab, Tobj, wv] = AGLMF_eq(Ss, Fs, struct('k', k), lam);
          info = struct('iters', numel(Tobj), 'alpha', wv(:)', 'obj', Tobj(:));
        else
          method = 'AGLMFW';
          opts = cfg.hyper; opts.k = k; opts.weight = rule;
          [lab, info] = AGLMFW(Ss, Fs, opts, lam);
        end
        elapsed = toc(t0);
        rowHyper = hyperStr;
        if isfield(info, 'model'), rowHyper = run_hyper_str(cfg.hyper, info.model); end
        m = Clustering8Measure(gt, lab);       % [F P R NMI ARI Entropy ACC Purity]
        a = info.alpha(end, :);
        fid = fopen(csvFile, 'a');
        fprintf(fid, '%s,%s,%s,%g,%d,%d,%s,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%d,%.3f,%s\n', ...
                name, method, rule, lam, seed, cfg.noiseView, rowHyper, m(7), m(4), m(8), m(1), ...
                m(2), m(3), m(5), info.iters, elapsed, ...
                strjoin(arrayfun(@(x) sprintf('%.4f', x), a, 'UniformOutput', false), ';'));
        fclose(fid);
        fid = fopen(labelFile, 'a');                % partitions, for the stability measure
        fprintf(fid, '%s,%s,%s,%g,%d,%d,%s,%s\n', name, method, rule, lam, seed, ...
                cfg.noiseView, rowHyper, sprintf('%d;', lab(:)'));
        fclose(fid);
        if seed == cfg.seeds(1) && isfield(info, 'obj')
          trace = info; if isfield(trace, 'H'), trace = rmfield(trace, 'H'); end
          save(fullfile(cfg.outDir, 'trace', sprintf('%s_%s_%s_lam%g_noise%d.mat', ...
               cfg.tag, name, rule, lam, cfg.noiseView)), 'trace', '-v7');
        end
        fprintf('%-9s %-16s lambda=%-6g seed=%-3d ACC=%.4f NMI=%.4f iters=%d (%.1fs)\n', ...
                name, rule, lam, seed, m(7), m(4), info.iters, elapsed);
      end
    end
  end
end
end

% =============================================================================================
function [Ss, F0, gt] = cached_views(root, cfg, name)
% Graphs and warm starts are computed once per dataset (full eigendecomposition plus sign
% convention) and reused by every rule, lambda and seed. A new decomposition may return another basis
% of a repeated eigenvalue (COIL20, view 3 of NGs, view 2 of ALOI-100), so the stored results need
% the stored cache.
% Parallel jobs may share the cache: it is written to a temporary file and renamed into place,
% so a reader never sees a half-written file, and an unreadable cache is rebuilt.
% With prep = 'sparse' the graphs stay sparse throughout (large data sets).
sparsePrep = strcmpi(cfg.prep, 'sparse');
suffix = ''; if sparsePrep, suffix = '_sparse'; end
cacheFile = fullfile(cfg.outDir, 'cache', sprintf('%s_noise%d%s.mat', name, cfg.noiseView, suffix));
if exist(cacheFile, 'file')
  try
    C = load(cacheFile);
    Ss = C.SsSparse;
    if ~sparsePrep, Ss = cellfun(@full, Ss, 'UniformOutput', false); end
    F0 = C.F0; gt = C.gt;
    return;
  catch err
    warning('run_experiments:cache', 'Rebuilding unreadable cache %s (%s)', cacheFile, err.message);
  end
end
[fea, gt] = load_dataset(fullfile(root, '..', 'datasets', [name '.mat']));
if cfg.noiseView
  rng(12345);
  fea{end + 1} = randn(size(fea{1}, 1), 100);          % uninformative view
end
k = numel(unique(gt));
tPrep = tic;
if sparsePrep
  [Ss, F0] = prepare_views_large(NormalizeData(fea), k, struct('signFix', true));
else
  [Ss, F0] = prepare_views(NormalizeData(fea), k, struct('eigSolver', 'eig', 'signFix', true));
end
fprintf('%s: graphs and warm starts built in %.1fs (%s)\n', name, toc(tPrep), cfg.prep);
SsSparse = cellfun(@sparse, Ss, 'UniformOutput', false);
tmpFile = [tempname(fileparts(cacheFile)) '.mat'];
save(tmpFile, 'SsSparse', 'F0', 'gt', '-v7');
[ok, msg] = movefile(tmpFile, cacheFile, 'f');
if ~ok
  if exist(tmpFile, 'file'), delete(tmpFile); end
  if ~exist(cacheFile, 'file'), error('run_experiments:cache', 'Cannot write %s: %s', cacheFile, msg); end
end
end

function ensure_dir(p)
% Another job may create the folder between the check and mkdir; that is not an error.
if exist(p, 'dir'), return; end
[ok, msg] = mkdir(p);
if ~ok && ~exist(p, 'dir'), error('run_experiments:mkdir', 'Cannot create %s: %s', p, msg); end
end

function s = run_hyper_str(hyper, model)
% Options recorded with each AGLMFW run: the model actually used (target, smoothing, viewScale)
% first, then any other overrides, so that every row says which model produced it even when the
% defaults were used.
h = struct();
f = fieldnames(model);
for i = 1:numel(f)
  if isfield(hyper, f{i}), h.(f{i}) = hyper.(f{i}); else, h.(f{i}) = model.(f{i}); end
end
f = fieldnames(hyper);
for i = 1:numel(f)
  if ~isfield(h, f{i}), h.(f{i}) = hyper.(f{i}); end
end
s = struct_to_str(h);
end

function s = struct_to_str(h)
f = fieldnames(h);
if isempty(f), s = 'default'; return; end
parts = cell(1, numel(f));
for i = 1:numel(f)
  val = h.(f{i});
  if islogical(val) || isnumeric(val), val = num2str(val); end
  parts{i} = sprintf('%s=%s', f{i}, val);
end
s = strjoin(parts, ';');
end
