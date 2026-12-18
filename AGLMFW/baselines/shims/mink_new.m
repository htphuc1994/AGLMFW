function [res, loc] = mink_new(list, k, dim, varargin)
%MINK_NEW The k smallest elements along a dimension: a sort-based stand-in for the compiled
%   MinMaxSelection routine (Windows-only binaries) used by the multi-view clustering toolbox.
%   [res, loc] = MINK_NEW(list, k, dim, ...) returns them in ascending order with their
%   locations; the 'sorting' option is accepted and ignored (results are always sorted).
if nargin < 3 || isempty(dim)
  dim = 1;
end
[res, loc] = sort(list, dim, 'ascend');
if dim == 1
  res = res(1:k, :); loc = loc(1:k, :);
else
  res = res(:, 1:k); loc = loc(:, 1:k);
end
end
