% Checks that a neighbour tied with the (K+1)-th gets no edge. The probabilistic K-nearest-neighbour
% weights are proportional to how much closer each neighbour is than the (K+1)-th, so a tied one has
% weight zero, but rounding error can leave about 1e-15. (1) prepare_views removes such weights from
% the NGs graphs, whose word counts tie exactly; (2) it changes nothing on CESC, which has no ties;
% (3) the submitted version (opts.legacy = true) keeps them; (4) prepare_views_large agrees.
% Run from the AGLMFW folder:  octave-cli -q tests/test_graph_ties.m
here = fileparts(mfilename('fullpath'));
root = fullfile(here, '..');
addpath(root, fullfile(root, 'funs'), fullfile(root, 'utils'));
warning('off', 'all');
fails = 0;
tiny = @(Ss) sum(cellfun(@(S) nnz(S > 0 & S < 1e-10), Ss));
expected = struct('NGs', 288, 'CESC', 0);              % entries of rounding error in the submitted graphs
for name = {'NGs', 'CESC'}
  [fea, gt] = load_dataset(fullfile(root, '..', 'datasets', [name{1} '.mat']));
  k = numel(unique(gt));
  X = NormalizeData(fea);
  S = prepare_views(X, k, struct());
  L = prepare_views(X, k, struct('legacy', true));
  P = prepare_views_large(X, k, struct('signFix', true));
  d = max(cellfun(@(a, b) full(max(max(abs(a - b)))), S(:), L(:)));
  e = max(cellfun(@(a, b) full(max(max(abs(a - b)))), S(:), P(:)));
  printf('%s: weights below 1e-10: %d (default), %d (sparse graphs), %d (submitted version); ', ...
         name{1}, tiny(S), tiny(P), tiny(L));
  printf('largest difference from the submitted graphs %.1e, from the sparse ones %.1e\n', d, e);
  fails = fails + (tiny(S) > 0) + (tiny(P) > 0) + (tiny(L) ~= expected.(name{1})) + (d > 1e-12) + (e > 1e-10);
end
if fails, error('test_graph_ties: %d checks failed', fails); end
disp('test_graph_ties: all checks passed');
