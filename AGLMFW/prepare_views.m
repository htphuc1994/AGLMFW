function [Ss, F0] = prepare_views(fea, k, opts)
%PREPARE_VIEWS Per-view normalised kNN graphs and spectral warm starts.
%   [Ss, F0] = PREPARE_VIEWS(fea, k, opts) follows the original AGLMF_main.m:
%   per-sample z-scoring, a probabilistic kNN graph (constructgraph.m), symmetric normalisation
%   D^-1/2 A D^-1/2, and the top-k eigenvectors as the warm start for F_v. A neighbour that ties
%   with the (K+1)-th has weight zero and is no edge; rounding error (weights near 1e-15) is removed,
%   except with opts.legacy = true, which keeps the submitted behaviour.
%
%   opts.knnGraph   neighbours in the graph (10, as submitted)
%   opts.eigSolver  'eig' (default: full decomposition, see spectral_warm_start.m; the basis of a
%                   repeated eigenvalue depends on the linear-algebra library)
%                   or 'svds' (as submitted). opts.legacy = true, the call of run.m through
%                   AGLMF_main.m, defaults to 'svds' so that it keeps reproducing the submission.
%   opts.eigOrder   'algebraic' (default with 'eig' since review round 2: the k largest
%                   eigenvalues, the spectral embedding of Eq. (2)) or 'magnitude' (the k largest
%                   absolute eigenvalues, what svds returns and what the first revision used).
%                   'svds' ranks by magnitude only, so it defaults to 'magnitude' and asking it
%                   for 'algebraic' is an error.
%   opts.signFix    make the largest-magnitude entry of each eigenvector positive (true).
%                   Eigenvectors are only defined up to sign, and AGLMFW's result depends on
%                   the sign through H = max(sum_v alpha_v M_v F_v, 0).

if nargin < 3 || isempty(opts), opts = struct(); end
if ~isfield(opts, 'knnGraph') || isempty(opts.knnGraph), opts.knnGraph = 10; end
legacy = isfield(opts, 'legacy') && ~isempty(opts.legacy) && opts.legacy;
if ~isfield(opts, 'eigSolver') || isempty(opts.eigSolver)
  if legacy, opts.eigSolver = 'svds'; else, opts.eigSolver = 'eig'; end
end
if ~any(strcmpi(opts.eigSolver, {'eig', 'svds'}))
  error('prepare_views:eigSolver', 'Unknown eigSolver ''%s'' (use ''eig'' or ''svds'').', opts.eigSolver);
end
if ~isfield(opts, 'eigOrder') || isempty(opts.eigOrder)
  if strcmpi(opts.eigSolver, 'svds'), opts.eigOrder = 'magnitude'; else, opts.eigOrder = 'algebraic'; end
end
if strcmpi(opts.eigSolver, 'svds') && ~strcmpi(opts.eigOrder, 'magnitude')
  error('prepare_views:eigOrder', ['svds ranks the eigenvalues by magnitude; use eigSolver ' ...
        '''eig'' for eigOrder ''%s''.'], opts.eigOrder);
end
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
  if ~legacy, A0(A0 < 1e-10) = 0; end           % a neighbour tied with the (K+1)-th has weight zero, not rounding error
  A0 = A0 - diag(diag(A0));
  A10 = (A0 + A0') / 2;
  D10 = diag(1 ./ sqrt(sum(A10, 2)));
  St = D10 * A10 * D10;
  if strcmpi(opts.eigSolver, 'eig')
    Ft = spectral_warm_start(St, k, opts.eigOrder, opts.signFix);
  else
    [Ft, ~, ~] = svds(St, k);                   % as submitted: the largest |eigenvalues|
    if opts.signFix
      [~, ix] = max(abs(Ft), [], 1);
      Ft = Ft .* sign(Ft(sub2ind(size(Ft), ix, 1:k)));
    end
  end
  Ss{t} = St;
  F0{t} = Ft;
end
end
