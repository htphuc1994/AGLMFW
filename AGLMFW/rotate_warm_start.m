function F = rotate_warm_start(F0, seed)
%ROTATE_WARM_START Seeded random orthogonal rotation of each view's warm start.
%   F = ROTATE_WARM_START(F0, seed) returns F{v} = F0{v} * Q_v with Q_v drawn uniformly (Haar)
%   from the orthogonal group. A spectral embedding is only defined up to such a rotation, so
%   repeating a run over seeds measures how sensitive the result is to initialisation.
%   An empty seed returns F0 unchanged. The same seed gives the same rotations for every rule
%   and lambda, so comparisons between rules are paired.

F = F0;
if nargin < 2 || isempty(seed)
  return;
end
rng(seed);
for t = 1:numel(F0)
  k = size(F0{t}, 2);
  [Q, Rq] = qr(randn(k));
  Q = Q * diag(sign(diag(Rq)));
  F{t} = F0{t} * Q;
end
end
