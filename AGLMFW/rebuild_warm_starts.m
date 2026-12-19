function rebuild_warm_starts(cacheFiles, archiveDir)
%REBUILD_WARM_STARTS Switch cached warm starts from the magnitude to the algebraic order.
%   rebuild_warm_starts(cacheFiles, archiveDir) takes caches written by run_experiments.m (fields
%   SsSparse, F0 and gt) whose warm starts were built in the first revision's order (the k
%   largest |eigenvalues|, see spectral_warm_start.m). For each file and view it
%     1. checks that the stored F0 has orthonormal eigenvector columns whose eigenvalues are the
%        k largest in magnitude (to 1e-8). The check uses eigenvalues, not vectors: a repeated
%        eigenvalue (NGs view 3 has the eigenvalue 1 twice) admits any basis of its eigenspace,
%        and a new decomposition may return another one;
%     2. keeps the stored F0 of the view bit for bit when the k largest eigenvalues are also the
%        k largest in magnitude (all the selected eigenvalues are positive), and otherwise
%        replaces it by the eigenvectors of the k largest eigenvalues;
%   and it copies the original file to archiveDir before saving the new one. The graphs
%   (including any appended noise view) and the labels stay bit-for-bit unchanged, so only the
%   warm starts of the views whose selection changes differ from the first revision.
%   Example (from this folder):
%     rebuild_warm_starts({'results_rev1/cache/NGs_noise0.mat'}, 'results_rev1/cache/magnitude')
root = fileparts(mfilename('fullpath'));
addpath(root, fullfile(root, 'funs'));
if ischar(cacheFiles), cacheFiles = {cacheFiles}; end
if ~exist(archiveDir, 'dir'), mkdir(archiveDir); end
for i = 1:numel(cacheFiles)
  f = cacheFiles{i};
  C = load(f);
  V = numel(C.SsSparse);
  F0 = C.F0;
  changed = [];
  for t = 1:V
    k = size(C.F0{t}, 2);
    S = full((C.SsSparse{t} + C.SsSparse{t}') / 2);
    ev = eig(S);
    [~, om] = sort(abs(ev), 'descend');
    [~, oa] = sort(ev, 'descend');
    Fs = C.F0{t};
    rq = sum(Fs .* (S * Fs), 1)';                 % eigenvalue of each stored column
    dev = max([abs(sort(rq) - sort(ev(om(1:k)))); ...
               max(max(abs(S * Fs - Fs .* rq'))); max(max(abs(Fs' * Fs - eye(k))))]);
    if dev > 1e-8
      error('rebuild_warm_starts:mismatch', ...
            '%s, view %d: the stored warm start is not the magnitude-ordered eigenvectors (deviation %g)', ...
            f, t, dev);
    end
    if ~isequal(sort(om(1:k)), sort(oa(1:k)))
      F0{t} = spectral_warm_start(C.SsSparse{t}, k, 'algebraic', true);
      changed(end + 1) = t; %#ok<AGROW>
    end
  end
  [~, nm, ext] = fileparts(f);
  copyfile(f, fullfile(archiveDir, [nm ext]));
  SsSparse = C.SsSparse; gt = C.gt;
  tmp = [tempname(fileparts(f)) '.mat'];
  save(tmp, 'SsSparse', 'F0', 'gt', '-v7');
  [ok, msg] = movefile(tmp, f, 'f');
  if ~ok, error('rebuild_warm_starts:write', 'Cannot write %s: %s', f, msg); end
  fprintf('%s: algebraic warm start for view(s) %s of %d\n', nm, mat2str(changed), V);
end
end
