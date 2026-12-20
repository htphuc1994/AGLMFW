% Checks of the spectral warm start: (1) spectral_warm_start takes the k largest eigenvalues by
% default and the k largest |eigenvalues| when asked; (2) prepare_views with default options takes
% the k largest eigenvalues, also on a graph with a large negative eigenvalue (NGs, view 3), while
% the legacy call (run.m through AGLMF_main.m) keeps svds, as submitted; (3) prepare_views rejects
% svds with the algebraic order, and unknown solvers.
% Run from the AGLMFW folder:  octave-cli -q tests/test_warm_start.m
here = fileparts(mfilename('fullpath'));
root = fullfile(here, '..');
addpath(root, fullfile(root, 'funs'), fullfile(root, 'utils'));
warning('off', 'all');
dataDir = fullfile(root, '..', 'datasets');
fails = 0;

% (1) A symmetric matrix whose second-largest |eigenvalue| is negative
randn('seed', 1);
[Q, ~] = qr(randn(6));
St = Q * diag([1 -0.95 0.6 0.3 0.1 -0.2]) * Q';
spanErr = @(F, idx) norm(Q(:, idx) - F * (F' * Q(:, idx)), 'fro');   % 0 when F spans Q(:, idx)
eA = spanErr(spectral_warm_start(St, 2), [1 3]);
eM = spanErr(spectral_warm_start(St, 2, 'magnitude'), [1 2]);
printf('spectral_warm_start: algebraic spans the eigenvalues {1, 0.6} (error %.1e), ', eA);
printf('magnitude spans {1, -0.95} (error %.1e)\n', eM);
fails = fails + (eA > 1e-10) + (eM > 1e-10);

% (2) NGs, whose third view has the eigenvalue -1
[fea, gt] = load_dataset(fullfile(dataDir, 'NGs.mat'));
k = numel(unique(gt));
X = NormalizeData(fea);
[Ss, Fd] = prepare_views(X, k, struct());                                    % default options
[~, Fe] = prepare_views(X, k, struct('eigSolver', 'eig', 'eigOrder', 'algebraic'));
[~, Fl] = prepare_views(X, k, struct('legacy', true));                       % svds, as submitted
rq = @(F, S) diag(F' * S * F)';                       % the eigenvalues that the columns belong to
top = true;
worst = Inf;
for t = 1:numel(Ss)
  [Vt, Dt] = eig(full((Ss{t} + Ss{t}') / 2));
  e = diag(Dt);
  es = sort(e, 'descend');
  top = top && max(abs(sort(rq(Fd{t}, Ss{t}), 'descend') - es(1:k)')) < 1e-8;
  [emin, imin] = min(e);
  if emin < worst, worst = emin; vneg = Vt(:, imin); tneg = t; end
end
% Basis-free: svds may return any basis of a repeated singular value, so test the span
pD = norm(Fd{tneg}' * vneg);
pL = norm(Fl{tneg}' * vneg);
same = isequal(Fd, Fe);
printf('NGs: default options equal eig/algebraic: %s; every view gets its %d largest eigenvalues: %s\n', ...
       {'NO', 'yes'}{same + 1}, k, {'NO', 'yes'}{top + 1});
printf(['NGs: the eigenvector of the most negative eigenvalue (%.3f, view %d) lies %.3f in the span ' ...
        'of the default warm start and %.3f in that of the legacy svds\n'], worst, tneg, pD, pL);
fails = fails + ~same + ~top + (pD > 1e-6) + (pL < 0.99);

% (3) Combinations that prepare_views must reject
bad = {struct('eigSolver', 'svds', 'eigOrder', 'algebraic'), struct('eigSolver', 'eigs')};
ids = {'prepare_views:eigOrder', 'prepare_views:eigSolver'};
names = {'svds with eigOrder algebraic', 'an unknown solver'};
for i = 1:numel(bad)
  try
    prepare_views(X, k, bad{i});
    got = 'no error';
  catch err
    got = err.identifier;
  end
  ok = strcmp(got, ids{i});
  printf('rejects %s: %s\n', names{i}, {'NO', 'yes'}{ok + 1});
  fails = fails + ~ok;
end

if fails == 0, printf('ALL WARM-START CHECKS PASSED\n'); else, printf('%d CHECK(S) FAILED\n', fails); end
