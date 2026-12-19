function [y_idx, Tobj, w] = AGLMF_eq(Ss, Fs, opts, lambda)
%AGLMF_EQ AGLMF as the equations of its paper state it: an implementation-matched control.
%   [labels, Tobj, w] = AGLMF_EQ(Ss, Fs, opts, lambda) runs the algorithm of AGLMF.m, the code
%   released by the authors of AGLMF (unchanged in this repository), with the five places where
%   that code departs from the updates of the AGLMF paper (Eqs. (9) to (12) of our manuscript)
%   brought into line with them:
%     1. consensus: H = max(sum_v w_v M_v F_v, 0) with weights w that sum to one. AGLMF.m
%        normalises the weights and then divides the sum by the number of views once more;
%     2. graph target: row i of M_v is fitted to row i of H F_v'. AGLMF.m uses row i of
%        F_v H', the transpose;
%     3. row problem: min 1/2 m'(diag(u_i) + lambda I)m - m'(diag(u_i) a_i + lambda z_i) on the
%        simplex, i.e. lambda in every coordinate. AGLMF.m adds lambda/2 to the coordinate i only;
%     4. reweighting: one vector u_i per view and row. AGLMF.m shares u_i across the views;
%     5. stopping: on the objective sum_v ||M_v - S_v||_1 (entrywise) + lambda ||M_v - H F_v'||_F^2.
%        AGLMF.m monitors sum_v ||M_v - H F_v'||_F^2 + ||S_v - M_v||_1 with the induced matrix
%        1-norm and no lambda, and stops at a relative change of 1e-8 or after 60 iterations
%        (after one pass of the updates before its loop).
%        Here the run stops at a relative change of opts.tol = 1e-8 (the tolerance of AGLMF.m)
%        or after opts.maxIter = 100 iterations (the cap of AGLMFW). With lambda = 1e-4 the
%        objective is dominated by the l1 term, which barely moves after the first graph update,
%        so AGLMFW's tolerance (1e-6) would stop after three to five iterations, before the
%        embedding settles (mean ACC about 0.60 instead of 0.70 on CESC, 3sources and Yale).
%   Everything else is as in AGLMF.m: dense n-by-n graphs, the l1 fidelity to the symmetrically
%   normalised graphs Ss, one reweighting step per iteration with u = 1 / (2 sqrt((m - a)^2 + eps)),
%   inverse-residual view weights w_v proportional to 1 / ||M_v - H F_v'||_F, F_v from svds, and
%   labels argmax_j H_ij. Third output: the final view weights w.
k = opts.k;
if ~isfield(opts, 'maxIter') || isempty(opts.maxIter), opts.maxIter = 100; end
if ~isfield(opts, 'tol') || isempty(opts.tol), opts.tol = 1e-8; end
v = numel(Ss);
n = size(Ss{1}, 1);
Rs = Fs;
M = cell(1, v); A0 = cell(1, v); U = cell(1, v);
for idx = 1:v
  M{idx} = full(Ss{idx});
  A0{idx} = M{idx} - diag(diag(M{idx}));
  U{idx} = ones(n, n);                          % (4) row i of U{idx} reweights row i of view idx
end
p = ones(1, v);
Tobj = zeros(opts.maxIter, 1);
for iter = 1:opts.maxIter
  w = p / sum(p);
  T = zeros(n, k);
  for idx = 1:v
    T = T + w(idx) * (M{idx} * Rs{idx});
  end
  Y = max(T, 0);                                % (1) no second division by the number of views
  for idx = 1:v
    [Ur, ~, Vr] = svds(M{idx}' * Y, k);
    Rs{idx} = Ur * Vr';
  end
  for idx = 1:v
    Z = Y * Rs{idx}';                           % (2) rows of H F_v'
    Mi = zeros(n);
    for i = 1:n
      ai = A0{idx}(i, :);
      ui = U{idx}(i, :);
      si = EProjSimplexdiag(ui .* ai + lambda * Z(i, :), ui + lambda);   % (3)
      U{idx}(i, :) = 1 ./ (2 * sqrt((si - ai) .^ 2 + eps));
      Mi(i, :) = si;
    end
    M{idx} = Mi;
  end
  obj = 0;
  for idx = 1:v
    Rv = M{idx} - Y * Rs{idx}';
    p(idx) = 1 / norm(Rv, 'fro');
    obj = obj + sum(sum(abs(Ss{idx} - M{idx}))) + lambda * norm(Rv, 'fro')^2;   % (5)
  end
  Tobj(iter) = obj;
  if iter > 1 && abs(Tobj(iter - 1) - obj) / Tobj(iter - 1) < opts.tol
    break;
  end
end
Tobj = Tobj(1:iter);
w = p / sum(p);
[~, y_idx] = max(Y, [], 2);
end
