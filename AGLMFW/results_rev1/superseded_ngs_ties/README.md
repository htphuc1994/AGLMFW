# NGs results superseded by the removal of rounding-error edges (30 December 2026)

A neighbour in the probabilistic 10-nearest-neighbour graph has a weight proportional to how much
closer it is than the eleventh nearest sample. A neighbour that ties with the eleventh therefore has
weight zero and is not an edge. The views of NGs are word counts, so exact ties occur, and in two of
its three views rounding error left such pairs weights of about 1e-15 instead of zero: 12 entries of
view 2 and 276 of view 3, of about 20,500 in all. No other dataset is affected.

These weights are too small to matter by themselves, except for AWP (see below). The graph update,
however, may raise any entry of the input graph that is not zero, so the 288 pairs counted as edges as
soon as the update was active: for lambda >= 3 in the revised model, for lambda >= 10 in the version
with the row-normalised target only (its grid has no value between 1 and 10), and for every lambda in
the first corrected model (symmetric target).

`prepare_views.m` and `prepare_views_large.m` now set weights below 1e-10 to zero (the submitted
version, `opts.legacy = true`, is unchanged; `tests/test_graph_ties.m` checks both). Every NGs
experiment of the manuscript that uses these graphs was run again on the corrected graphs, with the
same seeds; the warm starts, computed again, agree with the earlier ones up to rounding.

What changed:
- Nothing at lambda <= 1 in the revised model, with the graph update switched off, in the
  temperature sweep, or for AGLMF and AGLMF-eq: the partitions are identical.
- At lambda >= 3 the accuracy on NGs changed, mostly upwards. At lambda = 10, for example, it rose from
  0.338 to 0.895 with the quadratic rule, from 0.559 to 0.881 with Hedge, and from 0.965 to 0.970 with
  uniform weights.
- The label-free configuration of NGs scores 0.974 on clean data (0.976 before) and 0.974 with the
  noise view (unchanged).
- AWP: one of its ten partitions (seed 1); its mean accuracy stays at 0.619 and its mean NMI is 0.593
  (0.591 before). AWP computes its own embeddings, and a change of less than 1e-13 in them is enough
  to change this partition, so it was run with `OMP_NUM_THREADS=1`, as in `run_baselines_all.sh`.

This folder keeps the earlier results:
- the per-run CSVs (`runs_*.csv`), tracked;
- the partitions (`labels/`), seed-1 traces (`trace/`) and graphs with their warm starts (`cache/`)
  that the rerun changed, not tracked.

The analysis scripts never read this folder.
