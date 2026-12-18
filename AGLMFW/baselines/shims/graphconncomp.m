function [S, C] = graphconncomp(G, varargin)
%GRAPHCONNCOMP Connected components of a graph: a stand-in for the MATLAB Bioinformatics Toolbox
%   function, which Octave lacks. [S, C] = GRAPHCONNCOMP(G) returns the number of components S and
%   the 1-by-n component label of every node. The baselines that call it (GMC, MVGL) pass
%   symmetric graphs, for which the strongly connected components MATLAB returns by default equal
%   the connected components computed here; a warning flags any non-symmetric input.
n = size(G, 1);
if nnz(G - G') > 0
  warning('graphconncomp:asym', 'Non-symmetric graph: computing weakly connected components.');
end
A = spones(G) + spones(G');
C = zeros(1, n);
S = 0;
for s = 1:n
  if C(s), continue; end
  S = S + 1;
  C(s) = S;
  frontier = s;
  while ~isempty(frontier)
    [nb, ~] = find(A(:, frontier));
    nb = unique(nb);
    nb = nb(C(nb) == 0);
    C(nb) = S;
    frontier = nb';
  end
end
end
