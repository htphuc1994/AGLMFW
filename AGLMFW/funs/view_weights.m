function [alpha, state, Rval] = view_weights(rule, e, alpha, state, it, opts, fro)
%VIEW_WEIGHTS Closed-form view-weight update used by AGLMFW (corrected implementation).
%   [alpha, state, Rval] = VIEW_WEIGHTS(rule, e, alpha, state, it, opts, fro)
%
%   e      1-by-V per-view losses divided by a fixed scale (computed once at initialisation),
%          so the hyperparameters below mean the same thing on every dataset.
%   alpha  current weights (used by the online rules Hedge, EntropyAdam, UCB).
%   state  struct carried between iterations (Hedge history, Adam moment, UCB pulls, tau).
%   it     outer iteration number.
%   fro    1-by-V Frobenius residuals ||M - H F'||_F^2 (used by InverseResidual only).
%
%   Rval   value of the weight regulariser gamma*R(alpha) for the variational rules, so that
%          J = sum(alpha .* L) + scale * Rval is the joint objective AGLMFW decreases.
%          Rval = 0 for the heuristic and online rules: the descent guarantee of Proposition 3.2
%          does not cover them, so J is then the weighted loss alone, used only as the stopping
%          signal.
%
%   Variational rules, alpha = argmin_{alpha in simplex} alpha*e' + gamma*R(alpha):
%     Uniform           R = indicator of the uniform vector
%     Entropy           R = sum(alpha .* log(alpha)),        gamma = tau   (soft-min)
%     EntropyAdaptive   as Entropy, tau re-targeted to entropy Htarget during the first
%                       adaptIters iterations, then frozen
%     Sparsemax         R = 0.5 * ||alpha||^2,                gamma = 1
%     Quadratic         R = ||alpha||^2,                      gamma = gamma (alias Lcurve)
%     Entmax15          R = (sum(alpha.^1.5) - 1) / 0.75,     gamma = tauEnt (Tsallis 1.5)
%   Heuristic rules: InverseResidual (AGLMF), Power, Dirichlet, Tempered.
%   Online rules:    Hedge, EntropyAdam, UCB.

V = numel(e);
e = e(:)';
Rval = 0;
switch lower(rule)
  case 'uniform'
    alpha = ones(1, V) / V;

  case 'inverseresidual'           % AGLMF: alpha_v proportional to 1 / ||M - H F'||_F
    w = 1 ./ (sqrt(fro(:)') + eps);
    alpha = w / sum(w);

  case 'entropy'
    alpha = softmin(e, opts.tau);
    Rval = opts.tau * negentropy(alpha);

  case 'entropyadaptive'
    if it <= opts.adaptIters || ~isfield(state, 'tau')
      state.tau = target_tau(e, opts.Htarget);
    end
    alpha = softmin(e, state.tau);
    Rval = state.tau * negentropy(alpha);

  case 'hedge'
    w = alpha .* exp(-opts.eta * (e - min(e)));
    alpha = w / sum(w);

  case 'power'
    w = (max(e) - e) .^ opts.p;
    if sum(w) <= 0
      alpha = ones(1, V) / V;
    else
      alpha = w / sum(w);
    end

  case 'dirichlet'
    z = exp(-(e - min(e)) / opts.tau);
    alpha = (z + opts.beta) / sum(z + opts.beta);

  case 'sparsemax'
    alpha = proj_simplex(-e);
    Rval = 0.5 * sum(alpha .^ 2);

  case {'quadratic', 'lcurve'}
    alpha = proj_simplex(-e / (2 * opts.gamma));
    Rval = opts.gamma * sum(alpha .^ 2);

  case 'tempered'
    z = exp(-log(e + eps) / opts.T);
    alpha = z / sum(z);

  case 'entropyadam'
    if ~isfield(state, 'm')
      state.m = ones(1, V) / V;
    end
    state.m = opts.admBeta * state.m + (1 - opts.admBeta) * softmin(e, opts.tau);
    alpha = state.m / sum(state.m);

  case 'ucb'
    if ~isfield(state, 'pulls')
      state.pulls = zeros(1, V);
    end
    s = -e + opts.c * sqrt(log(it) ./ (state.pulls + eps));
    z = exp(s - max(s));
    alpha = z / sum(z);
    state.pulls = state.pulls + alpha;

  case 'entmax15'
    alpha = entmax15(-e / opts.tauEnt);
    Rval = opts.tauEnt * (sum(alpha .^ 1.5) - 1) / 0.75;

  otherwise
    error('view_weights:unknownRule', 'Unknown weighting rule "%s".', rule);
end
end

% ---------------------------------------------------------------------------------------------
function a = softmin(e, tau)
z = exp(-(e - min(e)) / tau);
a = z / sum(z);
end

function r = negentropy(a)
a = a(a > 0);
r = sum(a .* log(a));
end

function tau = target_tau(e, Htarget)
% Temperature whose soft-min weights have Shannon entropy Htarget. The entropy is increasing in
% tau, so bisection on log(tau) always converges (this replaces the original Newton step,
% whose derivative was identically zero).
V = numel(e);
if max(e) - min(e) < 1e-12 || Htarget >= log(V) - 1e-12
  tau = 1e12;
  return;
end
lo = log(1e-8);
hi = log(1e8);
for t = 1:100
  mid = 0.5 * (lo + hi);
  a = softmin(e, exp(mid));
  if -negentropy(a) < Htarget
    lo = mid;
  else
    hi = mid;
  end
end
tau = exp(0.5 * (lo + hi));
end

function x = proj_simplex(v)
% Euclidean projection onto the probability simplex.
x = EProjSimplex_new(v(:), 1);
x = x(:)';
end

function p = entmax15(z)
% 1.5-entmax (Peters, Niculae and Martins, 2019): p_j = [0.5*z_j - theta]_+^2, sum(p) = 1.
y = 0.5 * z;
lo = max(y) - 1;
hi = max(y);
for t = 1:100
  theta = 0.5 * (lo + hi);
  s = sum(max(y - theta, 0) .^ 2);
  if s > 1
    lo = theta;
  else
    hi = theta;
  end
end
p = max(y - 0.5 * (lo + hi), 0) .^ 2;
p = p / sum(p);
end
