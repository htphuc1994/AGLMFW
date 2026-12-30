function Ft = spectral_warm_start(St, k, order, signFix)
%SPECTRAL_WARM_START The k leading eigenvectors of a normalised graph, the warm start for F_v.
%   Ft = SPECTRAL_WARM_START(St, k) returns the eigenvectors of the symmetric matrix St that
%   belong to its k largest eigenvalues. They maximise Tr(F' St F) over F'F = I (Eq. (2) of the
%   paper), which makes them the spectral embedding of the view.
%
%   Ft = SPECTRAL_WARM_START(St, k, order, signFix)
%     order    'algebraic' (default): the k largest eigenvalues, as above;
%              'magnitude': the k largest absolute eigenvalues, which is what svds(St, k) returns.
%              The original AGLMF code (AGLMF_main.m) and the first revision used this order. The
%              two agree unless St has a negative eigenvalue whose magnitude exceeds its k-th
%              largest eigenvalue. In the revision's data this happens for one view of NGs, two
%              views of ORL and the appended noise view of five datasets.
%     signFix  make the largest-magnitude entry of each eigenvector positive (default true).
%              Eigenvectors are defined only up to sign, and the result of AGLMF and AGLMFW
%              depends on the sign through H = max(sum_v w_v M_v F_v, 0). For a repeated
%              eigenvalue (a disconnected graph) they are defined only up to a rotation, so
%              another linear-algebra library can return another basis; run_experiments.m
%              therefore reads the warm starts stored in results_rev1/cache/.
if nargin < 3 || isempty(order), order = 'algebraic'; end
if nargin < 4 || isempty(signFix), signFix = true; end
[Vv, Dv] = eig(full((St + St') / 2));
ev = diag(Dv);
switch lower(order)
  case 'algebraic'
    [~, ord] = sort(ev, 'descend');
  case 'magnitude'
    [~, ord] = sort(abs(ev), 'descend');
  otherwise
    error('spectral_warm_start:order', 'Unknown order ''%s''.', order);
end
Ft = Vv(:, ord(1:k));
if signFix
  [~, ix] = max(abs(Ft), [], 1);
  Ft = Ft .* sign(Ft(sub2ind(size(Ft), ix, 1:k)));
end
end
