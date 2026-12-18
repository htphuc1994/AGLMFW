function [labels, info] = adapt_mvgl(fea, k, seed, p)
%ADAPT_MVGL MVGL: graph learning for multi-view clustering (Zhan, Zhang, Guan and Wang, IEEE TCYB 2018).
%   Uses the authors' update functions (baselines_src/MVGL/tools: Updata_Sv, Updata_A, Updata_w)
%   unchanged, driven by the loop of their MVGL_demo.m. Their demo sets the number of neighbours
%   per data set (3 to 50); we use 15 with local updates (islocal = 1), the setting the demo uses
%   for most data sets, for every data set, and cap the outer loop at 100 iterations (the demo
%   has no cap). Features are standardised per sample, as for AGLMFW. MVGL is deterministic; its
%   labels are the connected components of the learned graph.
here = fileparts(mfilename('fullpath'));
src = {fullfile(here, '..', '..', 'baselines_src', 'MVGL', 'tools'), fullfile(here, 'shims')};
addpath(src{:}); cleanup = onCleanup(@() rmpath(src{:}));
knn = 15; if isfield(p, 'knn'), knn = p.knn; end
loc = 1; if isfield(p, 'islocal'), loc = p.islocal; end
X = cellfun(@(x) x', NormalizeData(fea), 'UniformOutput', false);   % d-by-n views
nv = numel(X); n = size(X{1}, 2);
S = zeros(n, n, nv);
for v = 1:nv
  S(:, :, v) = Updata_Sv(X{v}, k, knn, loc);
end
Sv = S / nv;
S0 = sum(Sv, 3);
J_old = 1; J_new = 10; it = 0;
while abs((J_new - J_old) / J_old) > 1e-3 && it < 100
  it = it + 1;
  [y, A, ~] = Updata_A(S0, k, loc);
  alpha = Updata_w(A, S);
  for i = 1:n
    for v = 1:nv
      Sv(:, i, v) = alpha(v, i) .* S(:, i, v);
    end
  end
  S0 = sum(Sv, 3);
  J_old = J_new;
  J_new = sum(sum((A - S0) .^ 2));
end
labels = y(:);
info = struct('iters', it, 'params', struct('knn', knn, 'islocal', loc));
end
