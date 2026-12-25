# Results superseded by the change of warm start (December 2026)

The first revision built the warm start of every view from the k eigenvectors of its normalised
graph with the largest **absolute** eigenvalues. That is what `svds` returns, and AGLMF's own code
(`AGLMF_main.m`) uses it. The spectral embedding of Eq. (2) of the revised manuscript takes the k
**largest** eigenvalues instead. The two choices differ only where a negative eigenvalue is larger
in magnitude than the k-th largest eigenvalue. On the revision's data that happens in these views:

| Data set | View | Negative eigenvalues selected |
| --- | --- | --- |
| NGs | 3 | 2 of 5 (one of them -1.00) |
| ORL | 2 | 1 of 40 |
| ORL | 4 | 7 of 40 |
| 3sources, with the noise view | noise view | 1 of 6 |
| COIL20, with the noise view | noise view | 4 of 20 |
| NUS, with the noise view | noise view | 1 of 12 |
| ORL, with the noise view | noise view | 16 of 40 |
| Yale, with the noise view | noise view | 5 of 15 |

ALOI-100 and the other views are unaffected: there the two choices select the same eigenvectors.

The warm start is now the k largest eigenvalues (`spectral_warm_start.m`; `prepare_views.m` and
`prepare_views_large.m` default to it). The caches of the affected settings were switched with
`rebuild_warm_starts.m`. The script keeps the graphs, the noise view and the warm starts of
unaffected views bit for bit; the old caches are in `results_rev1/cache/magnitude/`, which is not
tracked. Every experiment that touches an affected setting was then rerun with `rerun_round2.sh`.
The affected settings are clean NGs and ORL, and 3sources, COIL20, NGs, NUS, ORL and Yale with
the noise view.

This folder keeps the earlier results of those settings:
- the original per-run CSVs (`runs_*.csv`), tracked;
- their partitions (`labels/`) and seed-1 traces (`trace/`), not tracked.

`archive_superseded.py` moved the original files here and wrote copies without the affected rows
back to `results_rev1/`, so every other result is unchanged. The analysis scripts never read this
folder.
