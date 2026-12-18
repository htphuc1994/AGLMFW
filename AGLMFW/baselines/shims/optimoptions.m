function opts = optimoptions(solver, varargin)
%OPTIMOPTIONS Minimal stand-in for MATLAB's optimoptions, which Octave lacks: it drops the solver
%   name and passes the name-value pairs to optimset (AASC's solve_lambda.m uses
%   optimoptions('fsolve', 'Display', 'none'); Octave's 'off' is the equivalent of 'none').
args = varargin;
for i = 1:2:numel(args) - 1
  if strcmpi(args{i}, 'Display') && strcmpi(args{i + 1}, 'none'), args{i + 1} = 'off'; end
end
opts = optimset(args{:});
end
