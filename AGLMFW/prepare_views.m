function [Ss, F0] = prepare_views(fea, k, opts)
%PREPARE_VIEWS Per-view normalised kNN graphs and spectral warm starts.
%   [Ss, F0] = PREPARE_VIEWS(fea, k, opts) follows the original AGLMF_main.m:
%   per-sample z-scoring, a probabilistic kNN graph (constructgraph.m), symmetric normalisation
%   D^-1/2 A D^-1/2, and the top-k eigenvectors as the warm start for F_v.
%
%   opts.knnGraph   neighbours in the graph (10, as submitted)
%   opts.eigSolver  'svds' (as submitted) or 'eig' (deterministic full decomposition)
%   opts.signFix    make the largest-magnitude entry of each eigenvector positive (true).
%                   Eigenvectors are only defined up to sign, and AGLMFW's result depends on
%                   the sign through H = max(sum_v alpha_v M_v F_v, 0).

if ~isfield(opts, 'knnGraph') || isempty(opts.knnGraph), opts.knnGraph = 10; end
if ~isfield(opts, 'eigSolver') || isempty(opts.eigSolver), opts.eigSolver = 'svds'; end
if ~isfield(opts, 'signFix') || isempty(opts.signFix), opts.signFix = true; end

V = numel(fea);
n = size(fea{1}, 1);
Ss = cell(V, 1);
F0 = cell(1, V);
for t = 1:V
  X = zeros(size(fea{t}));
  for j = 1:n                                   % per-sample z-score, as in the submitted code
    X(j, :) = (fea{t}(j, :) - mean(fea{t}(j, :))) / std(fea{t}(j, :));
  end
  A0 = constructgraph(X', opts.knnGraph);
  A0 = A0 - diag(diag(A0));
  A10 = (A0 + A0') / 2;
  D10 = diag(1 ./ sqrt(sum(A10, 2)));
  St = D10 * A10 * D10;
  if strcmpi(opts.eigSolver, 'eig')
    [Vv, Dv] = eig((St + St') / 2);
    [~, ord] = sort(abs(diag(Dv)), 'descend');
    Ft = Vv(:, ord(1:k));
  else
    [Ft, ~, ~] = svds(St, k);
  end
  if opts.signFix
    [~, ix] = max(abs(Ft), [], 1);
    Ft = Ft .* sign(Ft(sub2ind(size(Ft), ix, 1:k)));
  end
  Ss{t} = St;
  F0{t} = Ft;
end
end
