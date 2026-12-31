function [y_idx, Tobj] = AGLMF_vec(Ss, Fs, opts, r2Temp)
%AGLMF_VEC The released AGLMF code (AGLMF.m) with its loop over the rows of each graph vectorised.
%   Same inputs, outputs, formulas and order of the updates as AGLMF.m, including its departures from
%   the equations of its paper; only the row-by-row projections are solved for all rows at once. On the
%   90 stored runs with the noise view it gives the same partitions and iteration counts as AGLMF.m, about
%   4 to 8 times faster and on NUS and Scene more than 10 times. run_experiments calls it as 'AGLMFvec'.
k = opts.k;
v = numel(Ss);
n = size(Ss{1}, 1);
p = ones(1, v);                                   % view weights before normalisation
Rs = Fs;
M = Ss(:)';
A0 = cellfun(@(S) S - diag(diag(S)), M, 'UniformOutput', false);
U = ones(n);                                      % row i is u{i} of AGLMF.m, shared by the views
E = (r2Temp / 2) * eye(n);                        % lambda/2 on one entry of each row
maxIter = 60;
for iter = 0:maxIter                              % iteration 0 is the pass before the loop of AGLMF.m
  T = zeros(n, k);
  for a = 1:v, T = T + (p(a) / sum(p)) * (M{a} * Rs{a}); end
  Y = max(T / v, 0);
  for a = 1:v
    [Ur, ~, Vr] = svds(M{a}' * Y, k);
    Rs{a} = Ur * Vr';
  end
  for a = 1:v
    M{a} = simplex_rows_diag(U .* A0{a} + r2Temp * (Rs{a} * Y'), U + E);
    U = 1 ./ (2 * sqrt((M{a} - A0{a}).^2 + eps));
  end
  if iter == 0, continue; end
  obj = 0;
  for a = 1:v
    r = norm(M{a} - Y * Rs{a}', 'fro');
    p(a) = 1 / r;
    obj = obj + r^2 + norm(Ss{a} - M{a}, 1);
  end
  Tobj(iter) = obj;
  if iter > 1, last = Tobj(iter - 1); else, last = 0; end
  if abs(obj - last) / last < 1e-8, break; end
end
[~, y_idx] = max(Y, [], 2);
end

function X = simplex_rows_diag(D, U)
% EProjSimplexdiag.m for every row at once: min 1/2 x'*diag(u)*x - x'*d with x >= 0 and sum(x) = 1.
% Same Newton steps and stopping rule; a row that has converged is not changed any more.
iU = 1 ./ U;
Q = D ./ U;
L = min(U - D, [], 2);
todo = (1:size(D, 1))';
count = 1;
while ~isempty(todo)
  W = iU(todo, :) .* L(todo) + Q(todo, :);
  pos = W > 0;
  f = sum(W .* pos, 2) - 1;
  L(todo) = L(todo) - f ./ sum(iU(todo, :) .* pos, 2);
  if count > 1000, break; end
  count = count + 1;
  todo = todo(abs(f) > 1e-8);
end
X = max(iU .* L + Q, 0);
end
