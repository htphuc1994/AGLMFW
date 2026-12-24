Early noise-view analysis of 18 December 2026, written before the runs with the row-normalised
target were complete. It is kept for the record and is superseded:

- robustness_rn/ and robustness_v3/ hold the analyses of the row-normalised target and of the
  revised model (analysis/noise_and_ablation.py --prefix rn | v3);
- Table 10 of the manuscript (tab_noise.tex) is computed by analysis/make_tables.py directly from
  the raw runs, not from this folder.

In particular, acc_drop_rownorm_lam1.csv here does not match the row-normalised column of
Table 10; use robustness_rn/acc_drop_lam1.csv instead.
