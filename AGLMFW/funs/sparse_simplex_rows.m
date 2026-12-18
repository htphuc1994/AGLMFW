function x = sparse_simplex_rows(p, q, I, n)
%SPARSE_SIMPLEX_ROWS Row-wise simplex QP restricted to the edges of a sparse graph.
%   x = SPARSE_SIMPLEX_ROWS(p, q, I, n) solves, for every row i = 1..n,
%
%       min_x  sum_k 0.5 * q_k * x_k^2 - p_k * x_k   over the entries k with I(k) = i
%       s.t.   x_k >= 0,  sum_k x_k = 1
%
%   where p, q (q > 0) and I are column vectors over the stored edges. This is the sparse
%   counterpart of simplex_rows.m: entries outside the graph are fixed at zero, so each
%   iteration costs O(nnz) instead of O(n^2). The scalar multiplier of each row is found by a
%   safeguarded Newton method run on all rows at once.

lo = -accumarray(I, p, [n 1], @max, 0);         % f(lo) = -1 < 0
hi = accumarray(I, q - p, [n 1], @max, 0);      % f(hi) >= 0
eta = 0.5 * (lo + hi);
for t = 1:200
  xr = (p + eta(I)) ./ q;
  f = accumarray(I, max(xr, 0), [n 1]) - 1;
  if max(abs(f)) < 1e-12
    break;
  end
  g = accumarray(I, (xr > 0) ./ q, [n 1]);
  neg = f < 0;
  lo(neg) = eta(neg);
  hi(~neg) = eta(~neg);
  etaNew = eta - f ./ max(g, realmin);
  out = ~(etaNew > lo & etaNew < hi);
  etaNew(out) = 0.5 * (lo(out) + hi(out));
  eta = etaNew;
end
x = max((p + eta(I)) ./ q, 0);
end
