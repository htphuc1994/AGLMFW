function score_labels(tag, outDir)
%SCORE_LABELS Score partitions written by an external runner (e.g. run_mflvc.py) with the same
%   metrics code as every other method, and write results_rev1/runs_<tag>.csv.
%   score_labels('base_MFLVC') reads labels_<tag>.csv (dataset,method,rule,lambda,seed,noiseView,
%   hyper,labels) and times_<tag>.csv (dataset,seed,seconds).
root = fullfile(fileparts(mfilename('fullpath')), '..');
addpath(root, fullfile(root, 'funs'), fullfile(root, 'utils'), fullfile(root, 'ClusteringMeasure'));
if nargin < 2, outDir = fullfile(root, 'results_rev1'); end
lines = strsplit(fileread(fullfile(outDir, ['labels_' tag '.csv'])), "\n");
tlines = strsplit(fileread(fullfile(outDir, ['times_' tag '.csv'])), "\n");
times = containers.Map();
for i = 1:numel(tlines)
  f = strsplit(strtrim(tlines{i}), ',');
  if numel(f) == 3, times([f{1} '_' f{2}]) = str2double(f{3}); end
end
csvFile = fullfile(outDir, ['runs_' tag '.csv']);
fid = fopen(csvFile, 'w');
fprintf(fid, ['dataset,method,rule,lambda,seed,noiseView,hyper,ACC,NMI,Purity,Fscore,' ...
              'Precision,Recall,ARI,iters,time_s,alpha\n']);
gts = containers.Map();
for i = 1:numel(lines)
  L = strtrim(lines{i});
  if isempty(L), continue; end
  f = strsplit(L, ',');
  ds = f{1};
  if ~isKey(gts, ds)
    [~, gt] = load_dataset(fullfile(root, '..', 'datasets', [ds '.mat']));
    gts(ds) = gt;
  end
  lab = str2double(strsplit(regexprep(f{8}, ';$', ''), ';'))';
  m = Clustering8Measure(gts(ds), lab);       % [F P R NMI ARI Entropy ACC Purity]
  t = NaN; key = [ds '_' f{5}]; if isKey(times, key), t = times(key); end
  fprintf(fid, '%s,%s,%s,%s,%s,%s,%s,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%s,%.3f,%s\n', ds, f{2}, ...
          f{3}, f{4}, f{5}, f{6}, f{7}, m(7), m(4), m(8), m(1), m(2), m(3), m(5), 'NaN', t, '');
end
fclose(fid);
fprintf('wrote %s\n', csvFile);
end
