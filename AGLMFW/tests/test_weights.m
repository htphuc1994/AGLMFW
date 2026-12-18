% Unit tests for funs/simplex_rows.m and funs/view_weights.m.
% Run from the AGLMFW folder:  octave-cli -q tests/test_weights.m
here = fileparts(mfilename('fullpath'));
addpath(fullfile(here, '..'), fullfile(here, '..', 'funs'));
rand('seed', 1); randn('seed', 1);
fails = 0;

% 1) simplex_rows agrees with a generic QP solver
worst = 0;
for trial = 1:20
  n = 6;
  P = randn(n); Q = 0.1 + 5 * rand(n);
  X = simplex_rows(P, Q);
  for i = 1:n
    idx = setdiff(1:n, i);                     % x_ii = 0
    xq = qp(ones(n - 1, 1) / (n - 1), diag(Q(i, idx)), -P(i, idx)', ones(1, n - 1), 1, ...
            zeros(n - 1, 1), []);
    worst = max(worst, max(abs(X(i, idx)' - xq)));
  end
  if any(abs(sum(X, 2) - 1) > 1e-9) || any(X(:) < 0) || any(diag(X) ~= 0)
    fails = fails + 1;
  end
end
printf('simplex_rows vs qp: max abs difference %.2e\n', worst);
if worst > 1e-6, fails = fails + 1; end

% 1b) sparse_simplex_rows agrees with a QP solver on each row's support
worstS = 0;
for trial = 1:20
  n = 7;
  S = sprand(n, n, 0.5) > 0; S(1:n+1:end) = false; S(sub2ind([n n], 1:n, mod(1:n, n) + 1)) = true;
  [I, J] = find(S); p = randn(numel(I), 1); q = 0.1 + 5 * rand(numel(I), 1);
  x = sparse_simplex_rows(p, q, I, n);
  for i = 1:n
    k = find(I == i); m = numel(k);
    xq = qp(ones(m, 1) / m, diag(q(k)), -p(k), ones(1, m), 1, zeros(m, 1), []);
    worstS = max(worstS, max(abs(x(k) - xq)));
  end
end
printf('sparse_simplex_rows vs qp: max abs difference %.2e\n', worstS);
if worstS > 1e-6, fails = fails + 1; end

% 2) every rule returns valid weights; variational rules are monotone in the loss
rules = {'Uniform', 'InverseResidual', 'Entropy', 'EntropyAdaptive', 'Hedge', 'Power', ...
         'Dirichlet', 'Sparsemax', 'Quadratic', 'Tempered', 'EntropyAdam', 'UCB', 'Entmax15'};
opts = struct('tau', 0.1, 'beta', 0.02, 'eta', 0.5, 'p', 1, 'T', 2, 'c', 1, 'gamma', 0.05, ...
              'tauEnt', 1, 'admBeta', 0.9, 'Htarget', 0.5 * log(4), 'adaptIters', 10);
e = [0.92 1.01 1.03 1.04];                       % normalised losses: view 1 is best
for r = 1:numel(rules)
  [a, ~] = view_weights(rules{r}, e, ones(1, 4) / 4, struct(), 1, opts, e .^ 2);
  ok = abs(sum(a) - 1) < 1e-9 && all(a >= 0);
  mono = all(diff(a) <= 1e-12);                  % losses increase left to right
  printf('%-16s alpha = [%s]  valid=%d  monotone=%d\n', rules{r}, ...
         strjoin(arrayfun(@(x) sprintf('%.3f', x), a, 'UniformOutput', false), ' '), ok, mono);
  if ~ok, fails = fails + 1; end
  if ~mono && ~strcmp(rules{r}, 'UCB'), fails = fails + 1; end
end

% 3) EntropyAdaptive reaches the target entropy
[a, st] = view_weights('EntropyAdaptive', e, ones(1, 4) / 4, struct(), 1, opts, e);
H = -sum(a .* log(a));
printf('EntropyAdaptive: target %.4f, achieved %.4f (tau = %.4g)\n', opts.Htarget, H, st.tau);
if abs(H - opts.Htarget) > 1e-6, fails = fails + 1; end

% 4) Quadratic rule equals the regularised minimiser argmin a*e' + gamma*||a||^2 (via qp)
aq = view_weights('Quadratic', e, [], struct(), 1, opts, e);
ref = qp(ones(4, 1) / 4, 2 * opts.gamma * eye(4), e', ones(1, 4), 1, zeros(4, 1), []);
printf('Quadratic vs qp: max abs difference %.2e\n', max(abs(aq(:) - ref)));
if max(abs(aq(:) - ref)) > 1e-6, fails = fails + 1; end

if fails == 0
  printf('ALL UNIT TESTS PASSED\n');
else
  printf('%d CHECK(S) FAILED\n', fails);
end
