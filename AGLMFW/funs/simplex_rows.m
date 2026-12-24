function X = simplex_rows(P, Q)
%SIMPLEX_ROWS Solve every row of the graph sub-problem (Eq. (32) of the AGLMF paper, Eq. (6) of
%   the manuscript) at once.
%   X = SIMPLEX_ROWS(P, Q) returns the n-by-n matrix whose i-th row solves
%
%       min_x  0.5 * x' * diag(Q(i,:)) * x - P(i,:) * x
%       s.t.   x >= 0,  sum(x) = 1,  x(i) = 0   (no self-loops)
%
%   Q must be strictly positive. The KKT conditions give x_j = max((P_ij + eta_i) / Q_ij, 0),
%   where the scalar eta_i makes the row sum to one. Each eta_i is found by a safeguarded
%   Newton method run on all rows simultaneously (no per-row loop).

n = size(P, 1);
diagIdx = 1:n+1:n*n;
P(diagIdx) = -Inf;                 % forces x_ii = 0
Pd = P; Pd(diagIdx) = NaN;         % max() ignores NaN

lo = -max(Pd, [], 2);              % f(lo) = -1 < 0
hi = max(Q - Pd, [], 2);           % f(hi) >= 0
eta = 0.5 * (lo + hi);

for t = 1:200
  Xr = (P + eta) ./ Q;             % implicit expansion over columns
  f = sum(max(Xr, 0), 2) - 1;
  if max(abs(f)) < 1e-12
    break;
  end
  g = sum((Xr > 0) ./ Q, 2);       % slope of f in eta
  neg = f < 0;
  lo(neg) = eta(neg);
  hi(~neg) = eta(~neg);
  etaNew = eta - f ./ max(g, realmin);
  out = ~(etaNew > lo & etaNew < hi);
  etaNew(out) = 0.5 * (lo(out) + hi(out));
  eta = etaNew;
end
X = max((P + eta) ./ Q, 0);
end
