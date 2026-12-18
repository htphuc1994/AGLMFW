function [x, fval, exitflag] = quadprog(H, f, A, b, Aeq, beq, lb, ub, x0, options)
%QUADPROG Minimal stand-in for MATLAB's quadprog (Optimization Toolbox), built on Octave's qp.
%   x = QUADPROG(H, f, A, b, Aeq, beq, lb, ub, x0, options) minimises 0.5*x'*H*x + f'*x subject to
%   A*x <= b, Aeq*x = beq and lb <= x <= ub. Only what the baselines use (LMVSC) is supported;
%   options are ignored. Without x0, the solver starts from the centre of the box projected onto
%   the equality constraint, or from zeros.
n = numel(f);
if nargin < 3, A = []; end
if nargin < 4, b = []; end
if nargin < 5, Aeq = []; end
if nargin < 6, beq = []; end
if nargin < 7 || isempty(lb), lb = -inf(n, 1); end
if nargin < 8 || isempty(ub), ub = inf(n, 1); end
if nargin < 9 || isempty(x0)
  x0 = zeros(n, 1);
  if ~isempty(Aeq) && size(Aeq, 1) == 1 && all(Aeq == Aeq(1))
    x0 = repmat(beq / (Aeq(1) * n), n, 1);      % e.g. the centre of the simplex
  end
end
if isempty(A)
  [x, obj, info] = qp(x0, H, f(:), Aeq, beq, lb(:), ub(:));
else
  [x, obj, info] = qp(x0, H, f(:), Aeq, beq, lb(:), ub(:), -inf(size(b(:))), A, b(:));
end
fval = obj;
exitflag = double(info.info == 0);
end
