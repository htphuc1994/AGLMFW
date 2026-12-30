function [Ss, F0] = prepare_views_large(fea, k, opts)
%PREPARE_VIEWS_LARGE Sparse version of prepare_views.m for large data sets.
%   [Ss, F0] = PREPARE_VIEWS_LARGE(fea, k, opts) builds the same graphs as prepare_views.m
%   (per-sample z-scoring, the probabilistic kNN graph of constructgraph.m, symmetric
%   normalisation D^-1/2 A D^-1/2) without forming any n-by-n dense matrix: distances are
%   computed in blocks of rows, the graph is stored as a sparse matrix, and the warm start comes
%   from eigs. Memory is O(n * chunk + n * knnGraph) instead of O(n^2).
%
%   opts.knnGraph   neighbours in the graph (10, as in prepare_views.m)
%   opts.chunk      rows per distance block (500)
%   opts.signFix    largest-magnitude entry of each eigenvector made positive (true)
%   opts.eigOrder   'algebraic' (default since review round 2: the k largest eigenvalues, eigs
%                   with 'la') or 'magnitude' (the k largest |eigenvalues|, eigs with 'lm', as
%                   in the first revision). On ALOI-100 the two select the same eigenvectors:
%                   the 100 selected eigenvalues of every view are positive (at least 0.976).
%
%   On the small data sets the graphs equal those of prepare_views.m to rounding error, and the
%   warm starts agree whenever the leading eigenvalues are distinct (eigs and eig may return
%   different bases of a repeated eigenvalue, e.g. one per connected component).

if nargin < 3, opts = struct(); end
if ~isfield(opts, 'knnGraph') || isempty(opts.knnGraph), opts.knnGraph = 10; end
if ~isfield(opts, 'chunk') || isempty(opts.chunk), opts.chunk = 500; end
if ~isfield(opts, 'signFix') || isempty(opts.signFix), opts.signFix = true; end
if ~isfield(opts, 'eigOrder') || isempty(opts.eigOrder), opts.eigOrder = 'algebraic'; end

V = numel(fea);
n = size(fea{1}, 1);
K = opts.knnGraph;
Ss = cell(V, 1);
F0 = cell(1, V);
for t = 1:V
  X = fea{t};
  s = std(X, 0, 2); s(s == 0) = eps;
  X = (X - mean(X, 2)) ./ s;                    % per-sample z-score, as in prepare_views.m
  sq = sum(X .^ 2, 2);
  I = zeros(n * (K + 1), 1); J = I; W = I; pos = 0;
  for r0 = 1:opts.chunk:n
    r = r0:min(r0 + opts.chunk - 1, n);
    D = max(real(sq(r) + sq' - 2 * (X(r, :) * X')), 0);
    [~, idx] = sort(D, 2);                       % stable, as in constructgraph.m
    for a = 1:numel(r)
      id = idx(a, 2:K + 2);
      di = D(a, id);
      w = (di(K + 1) - di) / (K * di(K + 1) - sum(di(1:K)) + eps);
      w(w < 1e-10) = 0;                          % as in prepare_views.m
      I(pos + (1:K + 1)) = r(a); J(pos + (1:K + 1)) = id; W(pos + (1:K + 1)) = w;
      pos = pos + K + 1;
    end
  end
  A0 = sparse(I, J, W, n, n);
  A0 = (A0 + A0') / 2;                           % constructgraph.m, issymmetric = 1
  A0 = A0 - spdiags(diag(A0), 0, n, n);
  A10 = (A0 + A0') / 2;
  d = 1 ./ sqrt(full(sum(A10, 2)));
  Dm = spdiags(d, 0, n, n);
  St = Dm * A10 * Dm;
  St = (St + St') / 2;
  v0 = 1 + 0.1 * cos((1:n)');                    % fixed start vector: reproducible eigs
  if strcmpi(opts.eigOrder, 'magnitude')        % the first revision: largest |eigenvalues|
    [Vv, Dv] = eigs(St, k, 'lm', struct('tol', 1e-10, 'maxit', 3000, 'disp', 0, 'v0', v0));
    [~, ord] = sort(abs(diag(Dv)), 'descend');
  else                                          % the k largest eigenvalues, as in Eq. (2)
    [Vv, Dv] = eigs(St, k, 'la', struct('tol', 1e-10, 'maxit', 3000, 'disp', 0, 'v0', v0));
    [~, ord] = sort(diag(Dv), 'descend');
  end
  Ft = Vv(:, ord);
  if opts.signFix
    [~, ix] = max(abs(Ft), [], 1);
    Ft = Ft .* sign(Ft(sub2ind(size(Ft), ix, 1:k)));
  end
  Ss{t} = St;
  F0{t} = Ft;
end
end
