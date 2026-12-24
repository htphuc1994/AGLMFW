function [y_idx, info] = AGLMFW(Ss, Fs, opts, lambda)
%AGLMFW One-step multi-view spectral clustering with automatic view weighting.
%   [labels, info] = AGLMFW(Ss, Fs, opts, lambda)
%
%   Model (weighted AGLMF, corrected version used in the revision):
%     min  sum_v alpha_v * L_v / c_v + gamma * s * R(alpha),
%     L_v = sum_ij phi(M_v - A_v) + lambda * ||M_v - H F_v'||_F^2,  phi(x) = sqrt(x^2+eps^2) - eps,
%     A_v = row-normalised kNN graph of view v,  c_v = ||A_v||_F^2,  s = fixed loss scale,
%     s.t. H >= 0,  F_v' F_v = I,  each row of M_v on the simplex over the edges of A_v,
%          alpha on the simplex.
%   The options target, smoothing and viewScale below select this model (the defaults);
%   'symmetric', 'standard' and 'none' reproduce the earlier corrected implementation, and
%   legacy = true the code as submitted.
%
%   Inputs
%     Ss{v}   n-by-n normalised similarity graph of view v (A_v = Ss{v} with zero diagonal,
%             row-normalised under the default target 'rownorm')
%     Fs{v}   n-by-k warm start for F_v (spectral embedding of view v)
%     lambda  weight of the factorisation term
%     opts    struct; fields (defaults):
%       k          number of clusters (required)
%       weight     weighting rule ('Dirichlet'); see funs/view_weights.m for the list. The descent
%                  guarantee of the manuscript (Proposition 3.2) covers 'Uniform', 'Entropy',
%                  'Quadratic', 'Sparsemax' and 'Entmax15', not the default
%       legacy     run the originally submitted implementation (false)
%       maxIter    maximum outer iterations (100; legacy 60)
%       tol        relative objective change to stop (1e-6; legacy 1e-8)
%       epsIRLS    smoothing of the l1 term, sqrt(x^2 + eps^2) (1e-6)
%       tau (0.1), beta (0.02), eta (0.5), p (1), T (2), c (1), gamma (0.05),
%       tauEnt (1), admBeta (0.9), Htarget (0.5*log(V)), adaptIters (10)
%       target     fidelity target in the l1 term: 'rownorm' uses diag(A_v 1)^-1 A_v, whose rows
%                  lie on the simplex like those of M_v; 'symmetric' uses A_v as given
%                  ('rownorm'; see the note in corrected_sparse)
%       smoothing  'shifted' sqrt(x^2 + eps^2) - eps, which is zero at x = 0 and so adds no
%                  constant n^2*eps to every view's loss, or 'standard' sqrt(x^2 + eps^2)
%                  ('shifted')
%       viewScale  'energy': each view's loss is divided by ||A_v||_F^2, so that the weights
%                  compare how well the shared embedding explains each view rather than how much
%                  edge energy each graph has; or 'none' ('energy')
%       updateGraph  learn the graphs (true); false keeps M_v = A_v, for the ablation study
%       sparseGraph  restrict each learned row to the edges of the input graph, as in the
%                  manuscript (true); false solves the rows over all off-diagonal entries
%                  (not used in the manuscript)
%
%   Outputs
%     labels  n-by-1 cluster labels, arg-max of each row of H (one-step: no k-means)
%     info    .obj (joint objective per iteration), .loss (iter-by-V), .alpha (iter-by-V),
%             .iters, .time, .H, .F (cell of the view embeddings F_v), .model (the target,
%             smoothing and viewScale used)

t0 = tic;
V = numel(Ss);
opts = set_defaults(opts, V);
if opts.legacy
  [y_idx, info] = legacy_aglmfw(Ss, Fs, opts, lambda);
  info.time = toc(t0);
  return;
end
model = struct('target', opts.target, 'smoothing', opts.smoothing, 'viewScale', opts.viewScale);
if opts.sparseGraph
  [y_idx, info] = corrected_sparse(Ss, Fs, opts, lambda);
  info.time = toc(t0);
  info.model = model;
  return;
end

n = size(Ss{1}, 1);
k = opts.k;
A = cell(1, V); M = cell(1, V); R = Fs;
for v = 1:V
  A{v} = Ss{v} - diag(diag(Ss{v}));
  if strcmpi(opts.target, 'rownorm'), A{v} = A{v} ./ sum(A{v}, 2); end
  M{v} = A{v};
end
alpha = ones(1, V) / V;
state = struct();
scale = [];
obj = zeros(opts.maxIter, 1);
lossHist = zeros(opts.maxIter, V);
alphaHist = zeros(opts.maxIter, V);
epsI = opts.epsIRLS;
c = ones(1, V);                                       % per-view loss scale (viewScale)
if strcmpi(opts.viewScale, 'energy'), c = cellfun(@(x) sum(x(:) .^ 2), A); end
shift = strcmpi(opts.smoothing, 'shifted') * epsI;    % smoothing offset, 0 for 'standard'

for it = 1:opts.maxIter
  % (a) consensus embedding H: exact non-negative least squares, since F_v' F_v = I
  T = zeros(n, k);
  w = alpha;
  if any(c ~= 1), w = (alpha ./ c) / sum(alpha ./ c); end
  for v = 1:V
    T = T + w(v) * (M{v} * R{v});
  end
  Y = max(T, 0);

  % (b) view embeddings F_v: orthogonal Procrustes (exact)
  for v = 1:V
    [U, ~, W] = svd(M{v}' * Y, 'econ');
    R{v} = U * W';
  end

  % (c) graphs M_v: one majorise-minimise (IRLS) step of Eq. (6) of the manuscript (Eq. (32) of
  %     the AGLMF paper), all rows at once
  %     (opts.updateGraph = false keeps the initial graphs fixed, for the ablation study)
  for v = 1:V
    if ~opts.updateGraph
      break;
    end
    D = Y * R{v}';                                    % target H F_v'
    Uw = 1 ./ (2 * sqrt((M{v} - A{v}) .^ 2 + epsI ^ 2));
    M{v} = simplex_rows(Uw .* A{v} + lambda * D, Uw + lambda);
  end

  % (d) per-view losses (smoothed l1 keeps the majorise-minimise descent exact)
  L = zeros(1, V); fro = zeros(1, V);
  for v = 1:V
    fro(v) = norm(M{v} - Y * R{v}', 'fro') ^ 2;
    L(v) = sum(sum(sqrt((M{v} - A{v}) .^ 2 + epsI ^ 2) - shift)) + lambda * fro(v);
  end
  L = L ./ c;
  if isempty(scale)
    scale = mean(L);                                  % fixed once: hyperparameters are scale-free
  end

  % (e) view weights
  [alpha, state, Rval] = view_weights(opts.weight, L / scale, alpha, state, it, opts, fro ./ c);

  obj(it) = sum(alpha .* L) + scale * Rval;
  lossHist(it, :) = L;
  alphaHist(it, :) = alpha;
  if it > 1 && abs(obj(it) - obj(it - 1)) / abs(obj(it - 1)) < opts.tol
    break;
  end
end

[~, y_idx] = max(Y, [], 2);
info = struct('obj', obj(1:it), 'loss', lossHist(1:it, :), 'alpha', alphaHist(1:it, :), ...
              'iters', it, 'time', toc(t0), 'H', Y, 'F', {R}, 'scale', scale, 'model', model);
end

% =============================================================================================
function [y_idx, info] = corrected_sparse(Ss, Fs, opts, lambda)
% Default implementation: M_v is supported on the edges of the initial kNN graph A_v (the graph
% re-weights existing edges and never adds new ones). Per iteration this costs
% O(n_v * (nnz * k + n * k^2)), i.e. linear in n for a fixed number of neighbours.
% ||M - H F'||_F^2 is computed exactly as ||m||^2 - 2 m'd + ||H||_F^2, because F' F = I.
V = numel(Ss);
n = size(Ss{1}, 1);
k = opts.k;
epsI = opts.epsIRLS;
I = cell(1, V); J = cell(1, V); a = cell(1, V); m = cell(1, V); offCount = zeros(1, V);
c = ones(1, V);                          % per-view loss scale (viewScale)
shifted = strcmpi(opts.smoothing, 'shifted');
for v = 1:V
  [I{v}, J{v}, a{v}] = find(sparse(Ss{v} - diag(diag(Ss{v}))));
  if strcmpi(opts.target, 'rownorm')
    % The rows of M_v must lie on the simplex, but the rows of a symmetrically normalised graph
    % sum to anything from about 0.3 to 3 on our data. With the 'symmetric' target the l1 term, and hence
    % the view weights, mostly measure that unavoidable row-sum gap, not view quality.
    rs = accumarray(I{v}, a{v}, [n 1]);
    a{v} = a{v} ./ rs(I{v});
  end
  m{v} = a{v};
  offCount(v) = n * n - numel(a{v});     % entries fixed at zero, each contributes epsI to l1
  if strcmpi(opts.viewScale, 'energy'), c(v) = sum(a{v} .^ 2); end
end
R = Fs;
alpha = ones(1, V) / V;
state = struct();
scale = [];
obj = zeros(opts.maxIter, 1);
lossHist = zeros(opts.maxIter, V);
alphaHist = zeros(opts.maxIter, V);
for it = 1:opts.maxIter
  Ms = cell(1, V);
  T = zeros(n, k);
  w = alpha;                                          % effective view weights in the objective
  if any(c ~= 1), w = (alpha ./ c) / sum(alpha ./ c); end
  for v = 1:V                                         % (a) H: exact NNLS
    Ms{v} = sparse(I{v}, J{v}, m{v}, n, n);
    T = T + w(v) * (Ms{v} * R{v});
  end
  Y = max(T, 0);
  for v = 1:V                                         % (b) F_v: orthogonal Procrustes
    [U, ~, W] = svd(full(Ms{v}' * Y), 'econ');
    R{v} = U * W';
  end
  L = zeros(1, V); fro = zeros(1, V);
  normH2 = norm(Y, 'fro') ^ 2;
  for v = 1:V                                         % (c) M_v: one IRLS step on the edges
    d = sum(Y(I{v}, :) .* R{v}(J{v}, :), 2);          % (H F_v')_ij on the edges
    if opts.updateGraph
      u = 1 ./ (2 * sqrt((m{v} - a{v}) .^ 2 + epsI ^ 2));
      m{v} = sparse_simplex_rows(u .* a{v} + lambda * d, u + lambda, I{v}, n);
    end
    fro(v) = sum(m{v} .^ 2) - 2 * sum(m{v} .* d) + normH2;
    if shifted
      L(v) = sum(sqrt((m{v} - a{v}) .^ 2 + epsI ^ 2) - epsI) + lambda * fro(v);
    else
      L(v) = sum(sqrt((m{v} - a{v}) .^ 2 + epsI ^ 2)) + offCount(v) * epsI + lambda * fro(v);
    end
  end
  L = L ./ c;
  if isempty(scale)
    scale = mean(L);
  end
  [alpha, state, Rval] = view_weights(opts.weight, L / scale, alpha, state, it, opts, fro ./ c);
  obj(it) = sum(alpha .* L) + scale * Rval;
  lossHist(it, :) = L;
  alphaHist(it, :) = alpha;
  if it > 1 && abs(obj(it) - obj(it - 1)) / abs(obj(it - 1)) < opts.tol
    break;
  end
end
[~, y_idx] = max(Y, [], 2);
info = struct('obj', obj(1:it), 'loss', lossHist(1:it, :), 'alpha', alphaHist(1:it, :), ...
              'iters', it, 'H', Y, 'F', {R}, 'scale', scale);
end

% =============================================================================================
function opts = set_defaults(opts, V)
d = struct('weight', 'Dirichlet', 'legacy', false, 'maxIter', 100, 'tol', 1e-6, ...
           'epsIRLS', 1e-6, 'tau', 0.1, 'beta', 0.02, 'eta', 0.5, 'p', 1, 'T', 2, 'c', 1, ...
           'gamma', 0.05, 'tauEnt', 1, 'admBeta', 0.9, 'Htarget', 0.5 * log(V), 'adaptIters', 10, ...
           'updateGraph', true, 'sparseGraph', true, 'target', 'rownorm', ...
           'smoothing', 'shifted', 'viewScale', 'energy');
if opts_has(opts, 'legacy') && opts.legacy
  d.maxIter = 60;
  d.tol = 1e-8;
end
f = fieldnames(d);
for i = 1:numel(f)
  if ~opts_has(opts, f{i})
    opts.(f{i}) = d.(f{i});
  end
end
end

function tf = opts_has(opts, name)
tf = isfield(opts, name) && ~isempty(opts.(name));
end

% =============================================================================================
% Originally submitted implementation, kept verbatim for regression checks (opts.legacy = true).
% Known issues, corrected above: the IRLS weight vector u{v} is shared across rows; the
% quadratic term adds lambda/2 to a single entry; the target is F H' instead of H F'; the loss
% uses the induced matrix 1-norm; EntropyAdaptive has a zero derivative; Lcurve has a sign error.
function [y_idx, info] = legacy_aglmfw(Ss, Fs, opts, r2Temp)
k = opts.k;
v = length(Ss);
[n, ~] = size(Ss{1});
max_iter = opts.maxIter;
for idx = 1:v
  Rs{idx} = Fs{idx};
  M{idx} = Ss{idx};
  A0{idx} = M{idx} - diag(diag(M{idx}));
  u{idx} = ones(1, n);
end
alpha = ones(1, v) / v;
tau = []; m = []; pulls = []; Tschedule = [];
alphaHist = zeros(max_iter, v);
for iter = 1:max_iter
  T = zeros(n, k);
  for idx = 1:v
    T = T + alpha(idx) * (M{idx} * Rs{idx});
  end
  Y = max(T, 0);
  for idx = 1:v
    [Ur, ~, Vr] = svds(M{idx}' * Y, k);
    Rs{idx} = Ur * Vr';
  end
  for idx = 1:v
    temp = Rs{idx} * Y';
    for i = 1:n
      ai = A0{idx}(i, :);
      di = temp(i, :);
      ei = zeros(1, n); ei(i) = 1;
      lambda = r2Temp;
      ad = u{idx} .* ai + lambda * di;
      si = EProjSimplexdiag(ad, u{idx} + (lambda / 2) * ei);
      u{idx} = 1 ./ (2 * sqrt((si - ai) .^ 2 + eps));
      M{idx}(i, :) = si;
    end
  end
  e = zeros(1, v);
  obj = 0;
  for idx = 1:v
    loss = norm(M{idx} - Y * Rs{idx}', 'fro') ^ 2 + norm(Ss{idx} - M{idx}, 1);
    e(idx) = loss;
    obj = obj + loss;
  end
  Tobj(iter) = obj;
  switch lower(opts.weight)
    case 'dirichlet'
      alpha = legacy_dirichlet(e, 0.1 * (max(e) - min(e)), 0.02);
    case 'entropy_soft_min'
      if iter == 1
        tau = 0.05 * max(std(e), 1e-12);
      else
        tau = 0.9 * tau;
      end
      z = exp(-(e - min(e)) / tau); alpha = z / sum(z);
    case 'hedge'
      g = e - min(e); w = alpha .* exp(-0.6 * g); alpha = w / sum(w);
    case 'power'
      w = (max(e) - e) .^ 1; alpha = w / sum(w);
    case 'entropyadaptive'
      if iter == 1, tau = 0.05 * std(e); end
      [alpha, tau] = legacy_entropy_adaptive(e, tau, 0.5 * log(v));
    case 'sparsemax'
      alpha = legacy_sparsemax(e);
    case 'entmax15'
      alpha = legacy_entmax15(e);
    case 'tempered'
      z = exp(-log(e + eps) / 2); alpha = z / sum(z);
    case 'entropyadam'
      if iter == 1, m = ones(1, v) / v; end
      z = exp(-(e - min(e)) / 0.1); at = z / sum(z);
      m = 0.9 * m + 0.1 * at; alpha = m / sum(m);
    case 'ucb'
      if iter == 1, pulls = zeros(1, v); end
      s = -e + 1 * sqrt(log(iter) ./ (pulls + eps)); s = s - max(s);
      z = exp(s); alpha = z / sum(z); pulls = pulls + alpha;
    case 'lcurve'
      b = e / (2 * 0.05); lam = (sum(b) - 1) / v;
      alpha = max(b - lam, 0); alpha = alpha / sum(alpha);
    otherwise
      error('AGLMFW:legacyRule', 'Legacy mode does not support rule "%s".', opts.weight);
  end
  alphaHist(iter, :) = alpha;
  if iter > 1 && abs(obj - Tobj(iter - 1)) / Tobj(iter - 1) < opts.tol
    Tobj = Tobj(1:iter);
    break;
  end
end
[~, y_idx] = max(Y, [], 2);
info = struct('obj', Tobj(:), 'alpha', alphaHist(1:iter, :), 'iters', iter, 'H', Y);
end

function alpha = legacy_dirichlet(e, tau, beta)
z = exp(-(e - min(e)) ./ tau);
alpha = (z + beta) ./ sum(z + beta);
end

function [alpha, tau] = legacy_entropy_adaptive(e, tauInit, Htarget)
tau = tauInit;
for t = 1:20
  z = exp(-(e - min(e)) / tau);
  alpha = z / sum(z);
  H = -sum(alpha .* log(alpha + eps));
  g = H - Htarget; if abs(g) < 1e-3, return; end
  dH_dt = dot(alpha, (e - sum(alpha .* e))) / tau ^ 2;
  tau = max(tau - g / (dH_dt + eps), 1e-12);
end
end

function alpha = legacy_sparsemax(e)
z = -e(:)';
zsort = sort(z, 'descend');
K = numel(zsort);
cssv = cumsum(zsort);
rho = find(zsort - (cssv - 1) ./ (1:K) > 0, 1, 'last');
theta = (cssv(rho) - 1) / rho;
alpha = max(z - theta, 0);
alpha = alpha / sum(alpha + eps);
end

function alpha = legacy_entmax15(e)
q = 1.5; z = -e;
lo = min(z) - 1; hi = max(z);
for it = 1:30
  tau = (lo + hi) / 2;
  phi = max((z - tau), 0) .^ (1 / (q - 1));
  s = sum(phi);
  if s > 1, lo = tau; else, hi = tau; end
end
alpha = phi / max(s, eps);
end
