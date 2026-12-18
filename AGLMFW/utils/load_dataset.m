function [fea, gt] = load_dataset(file)
%LOAD_DATASET Load a multi-view dataset stored either as (fea, gt) or as (X, Y).
%   [fea, gt] = LOAD_DATASET(file) returns a 1-by-V cell of n-by-d_v feature matrices and the
%   n-by-1 ground-truth labels (used for evaluation only).
S = load(file);
names = {'fea', 'X', 'data', 'features', 'F'};
fea = [];
for i = 1:numel(names)
  if isfield(S, names{i}), fea = S.(names{i}); break; end
end
labels = {'gt', 'gnd', 'label', 'labels', 'trueLabel', 'Y'};
gt = [];
for i = 1:numel(labels)
  if isfield(S, labels{i}), gt = S.(labels{i}); break; end
end
if isempty(fea) || isempty(gt)
  error('load_dataset:format', 'Could not find features and labels in %s.', file);
end
fea = fea(:)';
for v = 1:numel(fea)
  fea{v} = full(double(fea{v}));
end
gt = double(gt(:));
end
