"""Numbers quoted in the text of the revised manuscript that no table shows directly.

Every figure is computed from results_rev1, so the text can be checked against this report:
  1. average rank against the nine compared methods when AGLMFW uses one configuration fixed in
     advance (each main-text rule at lambda = 1) instead of the label-free choice;
  2. the label-free choice restricted to the rules covered by the descent guarantee;
  3. the configurations chosen without labels, clean and with the noise view;
  4. the Spearman correlation between the negative normalised cut and the accuracy;
  5. the total run time of the label-free configuration;
  6. how often the graph update changes the partition at small lambda;
  7. the noise view's weight under the direct transcription of the AGLMF loss, per data set;
  8. how many Hedge runs reach the iteration cap;
  9. under the direct transcription, how the weights follow the irregularity of the degrees;
 10. the effect of a 300-iteration cap on a sample of runs (cap300_<ds>);
 11. the clean-to-noisy degradation of AGLMFW against AGLMF as released and AGLMF-eq;
 12. AGLMF-eq against the released AGLMF on clean data, its weight for the noise view and its
     iterations;
 13. how often the inverse-residual and tempered rules give the same partition at lambda = 1;
 14. the composition of the cap-300 sample of item 10, and Hedge's change per data set and lambda;
 15. the runs of each rule that stop before the 100-iteration cap, and Hedge in the temperature
     sweep of Section 4.8 (runs_tsens_*);
 16. the mean run time and number of iterations by lambda, over the clean runs of the main experiment;
 17. the statistics quoted in Sections 4.5 and 4.7 and in Appendix C: the F form of the Friedman test, the
     test on smaller families of methods, AGLMFW against AGLMF over the nine datasets, and AGLMF-eq
     against the released AGLMF with the noise view.

    python3 analysis/supplementary_numbers.py      # after select_and_test.py and make_tables' inputs
Writes results_rev1/analysis/supplementary/report.txt.
"""
import argparse
import glob
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_tables import BASE, DATASETS, MAIN_RULES, method_runs, runs  # noqa: E402
from paired_test import paired_p  # noqa: E402
from select_and_test import COVERED, friedman_nemenyi, holm_vs_control, pick  # noqa: E402

GUARANTEED = COVERED   # uniform weights and the rules of Proposition 3.1, covered by Proposition 3.2
LABEL_COLS = ["dataset", "method", "rule", "lambda", "seed", "noiseView", "hyper", "labels"]


def labels(R: Path, pattern: str) -> pd.DataFrame:
    files = sorted(glob.glob(str(R / pattern)))
    if not files:
        sys.exit(f"no partitions ({pattern}): they are not in the repository; repeat the experiments first")
    d = pd.concat([pd.read_csv(f, header=None, names=LABEL_COLS) for f in files], ignore_index=True)
    return d.drop_duplicates(subset=["dataset", "rule", "lambda", "seed", "noiseView"])


def select(summary: pd.DataFrame, rules=None) -> pd.DataFrame:
    """The configuration with the smallest normalised cut among the non-degenerate ones (Algorithm 3.2),
    with the tie rule of select_and_test.pick."""
    s = summary.assign(degenerate=summary["degenerate"].astype(bool))
    if rules is not None:
        s = s[s.rule.isin(rules)]
    rows = [pick(g, "ncut") for _, g in s.groupby("dataset")]
    return pd.DataFrame(rows)[["dataset", "rule", "lambda", "ACC_mean"]].set_index("dataset")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(Path(__file__).resolve().parents[1] / "results_rev1"))
    args = ap.parse_args()
    R = Path(args.results)
    A = R / "analysis"
    out = A / "supplementary"
    out.mkdir(parents=True, exist_ok=True)
    L = []

    # 1. fixed configurations against the compared methods (same inputs as tab_baselines.tex)
    M = method_runs(R, A)
    others = [m for m in ["AGLMF"] + BASE if m in M and len(M[m]) == len(DATASETS)]
    acc = pd.DataFrame({m: {ds: M[m][ds]["ACC"].mean() for ds in DATASETS} for m in others})
    v3 = runs(R, "runs_v3_*.csv")
    v3 = v3[v3["noiseView"] == 0]
    L.append("1. Average rank among the 11 methods (inputs of tab_baselines.tex) with AGLMFW fixed in advance")
    t = acc.copy()
    t["AGLMFW"] = {ds: M["AGLMFW"][ds]["ACC"].mean() for ds in DATASETS}
    avg = friedman_nemenyi(t)[3]
    L.append(f"   label-free choice (tab_baselines.tex): rank {avg['AGLMFW']:.2f}, place "
             f"{list(avg.index).index('AGLMFW') + 1} of {len(avg)}")
    for r in MAIN_RULES:
        t = acc.copy()
        g = v3[(v3.rule == r) & (v3["lambda"] == 1)].groupby("dataset")["ACC"].mean()
        t["AGLMFW"] = g.reindex(DATASETS)
        avg = friedman_nemenyi(t)[3]
        best_other = avg.drop("AGLMFW").idxmin()
        L.append(f"   {r:16s} lambda=1: mean ACC {g.mean():.3f}, rank {avg['AGLMFW']:.2f}, place "
                 f"{list(avg.index).index('AGLMFW') + 1} of {len(avg)} (best other: {best_other} "
                 f"{avg[best_other]:.2f})")

    # 2 and 3. label-free choice: all 13 rules against the guaranteed ones
    L.append("")
    for part, prefix in [("clean", "v3"), ("noise", "noise_v3")]:
        s = pd.read_csv(A / prefix / "summary_with_criteria.csv")
        a, g = select(s), select(s, GUARANTEED)
        L.append(f"2/3. {part}: all 13 rules mean ACC {a.ACC_mean.mean():.3f}; guaranteed rules only "
                 f"({', '.join(GUARANTEED)}) {g.ACC_mean.mean():.3f}")
        for ds in DATASETS:
            L.append(f"   {ds:9s} {a.loc[ds, 'rule']:>16s} {a.loc[ds, 'lambda']:>5g} {a.loc[ds, 'ACC_mean']:.3f}"
                     f"   | guaranteed: {g.loc[ds, 'rule']:>10s} {g.loc[ds, 'lambda']:>5g} "
                     f"{g.loc[ds, 'ACC_mean']:.3f}")
        nog = [ds for ds in DATASETS if a.loc[ds, "rule"] not in GUARANTEED]
        L.append(f"   chosen rule without the guarantee on {len(nog)} of 9: {', '.join(nog)}")

    # 4. criterion against accuracy
    L.append("")
    for part, prefix in [("clean", "v3"), ("noise", "noise_v3")]:
        c = pd.read_csv(A / prefix / "criterion_vs_acc_spearman.csv").set_index("dataset")["ncut"]
        L.append(f"4. {part}: Spearman(-Ncut, ACC) over the configurations: mean {c.mean():.3f}, min "
                 f"{c.min():.2f} ({c.idxmin()}), max {c.max():.2f} ({c.idxmax()}); positive on "
                 f"{int((c > 0).sum())} of {len(c)}")

    # 5. run time of the label-free configuration (one process per run, wall-clock)
    L.append("")
    for part, pat in [("clean", "runs_v3_*.csv"), ("noise", "runs_noise_v3_*.csv")]:
        d = runs(R, pat)
        d = d[d["noiseView"] == (part == "noise")]
        t = d.groupby("dataset")["time_s"].agg(["count", "sum"])
        L.append(f"5. {part}: {int(t['count'].min())}-{int(t['count'].max())} runs per data set; total "
                 f"{t['sum'].min() / 3600:.2f} h ({t['sum'].idxmin()}) to {t['sum'].max() / 3600:.2f} h "
                 f"({t['sum'].idxmax()}); all nine {t['sum'].sum() / 3600:.1f} h")
    al = runs(R, "runs_aloi100_*.csv")
    if not al.empty:
        al = al[(al.dataset == "ALOI100") & (al.method == "AGLMFW")]
        L.append(f"   ALOI-100: {len(al)} runs, total {al['time_s'].sum() / 3600:.1f} h, "
                 f"median {al['time_s'].median():.0f} s per run")

    # 6. graph update at small lambda: identical partitions
    L.append("")
    on, off = labels(R, "labels_v3_*.csv"), labels(R, "labels_abl_v3_*.csv")
    k = ["dataset", "rule", "seed"]
    off = off[off.noiseView == 0]
    for lam in [1, 3]:
        m = on[(on["lambda"] == lam) & (on.noiseView == 0)].merge(off, on=k, suffixes=("", "_off"))
        same = m["labels"] == m["labels_off"]
        diff = m.loc[~same].groupby(["dataset", "rule"]).size()
        L.append(f"6. update on (lambda={lam}) against off (lambda cancels): {int(same.sum())} of {len(m)} "
                 f"partitions identical" + ("; differ: " + ", ".join(f"{d} {r} ({n})" for (d, r), n in
                                                                   diff.items()) if lam == 1 else ""))
    chk = labels(R, "labels_lamchk_*.csv")
    if chk.empty:
        L.append("   lambda 0.01 and 0.1: no labels_lamchk_*.csv yet")
    else:
        base = on[(on["lambda"] == 1) & (on.noiseView == 0)]
        for lam in sorted(chk["lambda"].unique()):
            m = chk[chk["lambda"] == lam].merge(base, on=k, suffixes=("", "_1"))
            same = m["labels"] == m["labels_1"]
            diff = m.loc[~same].groupby(["dataset", "rule"]).size()
            L.append(f"   lambda={lam:g} against lambda=1: {int(same.sum())} of {len(m)} partitions identical "
                     f"({m.rule.nunique()} rules, {m.dataset.nunique()} data sets)"
                     + ("; differ: " + ", ".join(f"{d} {r} ({n})" for (d, r), n in diff.items()) if len(diff) else ""))

    # 7. direct transcription (symmetric target): noise view's weight per data set
    L.append("")
    s = runs(R, "runs_noise_sym_*.csv")
    s = s[s["noiseView"] == 1]
    V = s["alpha"].astype(str).str.strip(";").str.count(";") + 1
    s = s.assign(share=s["alpha"].astype(str).str.strip(";").str.split(";").str[-1].astype(float) * V, V=V)
    for lam in sorted(s["lambda"].unique()):
        g = s[s["lambda"] == lam].groupby(["dataset", "rule"]).agg(share=("share", "mean"), V=("V", "first"))
        L.append(f"7. symmetric target, lambda={lam:g}: noise weight / uniform share")
        for r in ["Entropy", "Quadratic", "Hedge"]:
            x = g.xs(r, level="rule")
            allw = [ds for ds in x.index if x.loc[ds, "share"] >= 0.995 * x.loc[ds, "V"]]
            L.append(f"   {r:9s} (nearly) all of the weight, alpha >= 0.995, on {len(allw)} ({', '.join(allw)}); "
                     + ", ".join(f"{ds} {x.loc[ds, 'share']:.2f}" for ds in x.index))

    # 8. Hedge and the iteration cap (clean and noisy runs, as in analysis/convergence.py)
    L.append("")
    both = pd.concat([runs(R, "runs_v3_*.csv"), runs(R, "runs_noise_v3_*.csv")], ignore_index=True)
    both = both.drop_duplicates(subset=["dataset", "rule", "lambda", "seed", "noiseView"])
    h = both[both.rule == "Hedge"]
    L.append(f"8. Hedge: {int((h['iters'] >= 100).sum())} of {len(h)} runs (clean and noisy) reach the 100-iteration "
             "cap; share stopping early: " + ", ".join(f"{r} {(both[both.rule == r]['iters'] < 100).mean():.1%}"
                                                       for r in GUARANTEED + ["EntropyAdaptive"]))

    # 9. direct transcription: the weights rank the views by the irregularity of their degrees
    L.append("")
    import numpy as np
    import scipy.io as sio
    import scipy.sparse as sp
    from scipy.stats import spearmanr
    grid = runs(R, "runs_grid_*.csv")
    grid = grid[grid["noiseView"] == 0]
    irr = {}
    for ds in DATASETS:
        v = []
        for g in sio.loadmat(R / "cache" / f"{ds}_noise0.mat")["SsSparse"].ravel():
            g = sp.csr_matrix(g, dtype=float)
            g.setdiag(0)
            v.append(float(np.abs(1 - np.asarray(g.sum(axis=1)).ravel()).sum()))
        irr[ds] = v
    for lam in sorted(grid["lambda"].unique()):
        if lam > 1:
            continue
        parts = []
        for r in ["Entropy", "Entmax15", "Quadratic", "Hedge"]:
            rho = []
            for ds in DATASETS:
                x = grid[(grid.dataset == ds) & (grid.rule == r) & (grid["lambda"] == lam)]
                a = np.vstack([[float(z) for z in str(s).strip(";").split(";")] for s in x["alpha"]]).mean(0)
                rho.append(spearmanr(irr[ds], a).correlation if np.ptp(a) > 1e-12 else np.nan)
            parts.append(f"{r} -1.00 on {sum(1 for x in rho if x <= -0.999)} of 9")
        L.append(f"9. symmetric target, lambda={lam:g}: Spearman(degree irregularity sum_i |1 - row sum|, "
                 "mean weight): " + "; ".join(parts))

    # 10. the iteration cap: a sample of v3 runs repeated with a cap of 300 iterations (cap300_<ds>)
    L.append("")
    cap = runs(R, "runs_cap300_*.csv")
    if cap.empty:
        L.append("10. cap 300: no runs_cap300_*.csv yet")
    else:
        v3 = runs(R, "runs_v3_*.csv")
        key = ["dataset", "rule", "lambda", "seed"]
        m = cap.merge(v3[key + ["ACC", "iters"]], on=key, suffixes=("_300", "_100"))
        capped = m[m.iters_100 >= 100]
        L.append(f"10. cap 300 against cap 100: {len(m)} runs ({m.dataset.nunique()} data sets, lambda 1 and 10, "
                 f"seeds 1-3), {len(capped)} of them at the 100-iteration cap; mean ACC change in points, all runs: "
                 + ", ".join(f"{r} {100 * (d.ACC_300 - d.ACC_100).mean():+.2f}" for r, d in m.groupby("rule"))
                 + "; capped runs only: "
                 + ", ".join(f"{r} {100 * (d.ACC_300 - d.ACC_100).mean():+.2f}" for r, d in capped.groupby("rule")))
        h = m[m.rule == "Hedge"]
        L.append("    Hedge per data set (all runs): "
                 + ", ".join(f"{ds} {100 * (d.ACC_300 - d.ACC_100).mean():+.1f}" for ds, d in h.groupby("dataset")))

    # 11. clean-to-noisy degradation of the label-free AGLMFW against AGLMF as released and AGLMF-eq
    L.append("")
    from scipy.stats import wilcoxon
    from make_tables import selected_runs
    wc = {ds: s.mean() for ds, s in selected_runs(R, A, "v3").items()}
    wn = {ds: s.mean() for ds, s in selected_runs(R, A, "noise_v3").items()}
    drop_w = 100 * (np.mean(list(wc.values())) - np.mean(list(wn.values())))
    for name, pc, pn in [("AGLMF", "runs_aglmf_*.csv", "runs_aglmfnoise_*.csv"),
                         ("AGLMF-eq", "runs_aglmfeq_*.csv", "runs_aglmfeqnoise_*.csv")]:
        c, n = runs(R, pc), runs(R, pn)
        if c.empty or n.empty:
            L.append(f"11. degradation against {name}: runs missing")
            continue
        cm = c.drop_duplicates(subset=["dataset", "seed"]).groupby("dataset").ACC.mean()
        nm = n.drop_duplicates(subset=["dataset", "seed"]).groupby("dataset").ACC.mean()
        D = pd.Series({ds: (cm[ds] - nm[ds]) - (wc[ds] - wn[ds]) for ds in DATASETS})
        L.append(f"11. degradation: {name} {100 * (cm.mean() - nm.mean()):.2f} points ({cm.mean():.3f} to "
                 f"{nm.mean():.3f}), AGLMFW {drop_w:.2f}; AGLMFW degrades less by {100 * D.mean():.2f} points on "
                 f"average, less on {int((D > 0).sum())} of 9 data sets; Wilcoxon over the nine data sets "
                 f"p = {wilcoxon(D.values).pvalue:.4f}; per data set " + ", ".join(f"{ds} {100 * v:+.1f}" for ds, v in D.items()))

    # 12. AGLMF-eq: the weight its inverse-residual rule gives the noise view, and its iterations
    e, en = runs(R, "runs_aglmfeq_*.csv"), runs(R, "runs_aglmfeqnoise_*.csv")
    if not en.empty:
        sh = en["alpha"].map(lambda a: float(str(a).split(";")[-1]) * len(str(a).split(";")))
        both_e = pd.concat([e, en], ignore_index=True)
        L.append("12. AGLMF-eq: noise view's weight / uniform share, mean per data set: "
                 + ", ".join(f"{ds} {v:.2f}" for ds, v in sh.groupby(en["dataset"]).mean().items())
                 + f"; iterations median {both_e.iters.median():.0f}, range {both_e.iters.min()} to {both_e.iters.max()}")
    a = runs(R, "runs_aglmf_*.csv")
    if not e.empty and not a.empty:
        less, more = [], []
        for ds in DATASETS:
            x = e[e.dataset == ds].drop_duplicates(subset=["seed"]).set_index("seed")["ACC"].sort_index()
            y = a[a.dataset == ds].drop_duplicates(subset=["seed"]).set_index("seed")["ACC"].sort_index()
            common = x.index.intersection(y.index)
            d = x.loc[common] - y.loc[common]
            if paired_p(x.loc[common], y.loc[common], ds) < 0.05:
                (less if d.mean() < 0 else more).append(ds)
        L.append("12. AGLMF-eq against the released AGLMF, clean data (paired Wilcoxon over the seeds, p < 0.05): "
                 f"less accurate on {len(less)} of 9 ({', '.join(less)}), more accurate on {len(more)}"
                 + (f" ({', '.join(more)})" if more else ""))

    # 13. inverse residual and tempered inverse loss at lambda = 1 (Section 3.1 and the appendix on further weighting rules)
    lb = labels(R, "labels_v3_*.csv")
    x = lb[(lb["lambda"] == 1) & (lb["noiseView"] == 0) & lb["rule"].isin(["InverseResidual", "Tempered"])]
    pv = x.pivot_table(index=["dataset", "seed"], columns="rule", values="labels", aggfunc="first")
    L.append(f"13. inverse residual and tempered (tau = 2), lambda = 1, clean: identical partitions in "
             f"{int((pv['InverseResidual'] == pv['Tempered']).sum())} of {len(pv)} runs")

    # 14. the cap-300 sample of item 10: what it contains, and Hedge's change per data set and lambda
    L.append("")
    cap = runs(R, "runs_cap300_*.csv")
    if not cap.empty:
        v3 = runs(R, "runs_v3_*.csv")
        key = ["dataset", "rule", "lambda", "seed"]
        m = cap.merge(v3[key + ["ACC", "iters"]], on=key, suffixes=("_300", "_100"))
        fmt = lambda xs: ", ".join(f"{x:g}" if isinstance(x, float) else str(x) for x in sorted(xs))
        L.append(f"14. cap-300 sample: {len(m)} clean runs; data sets {fmt(m.dataset.unique())}; rules "
                 f"{fmt(m.rule.unique())}; lambda {fmt(m['lambda'].unique())}; seeds {fmt(m.seed.unique())}; "
                 "runs at the 100-iteration cap per rule: "
                 + ", ".join(f"{r} {int((d.iters_100 >= 100).sum())} of {len(d)}" for r, d in m.groupby("rule")))
        h = m[m.rule == "Hedge"]
        L.append("    Hedge mean ACC change (points) by lambda: "
                 + ", ".join(f"{lam:g} {100 * (d.ACC_300 - d.ACC_100).mean():+.1f}" for lam, d in h.groupby("lambda"))
                 + f"; without BRCA {100 * (h[h.dataset != 'BRCA'].ACC_300 - h[h.dataset != 'BRCA'].ACC_100).mean():+.1f}")

    # 15. runs that stop before the 100-iteration cap, per rule (main experiment, clean and noisy runs,
    #     every lambda), and Hedge in the temperature sweep of Section 4.8 (runs_tsens_*, lambda = 1)
    L.append("")
    from make_tables import OTHER_RULES
    L.append("15. stop before the 100-iteration cap (clean and noisy runs, every lambda): "
             + ", ".join(f"{r} {(both[both.rule == r]['iters'] < 100).mean():.1%} of {int((both.rule == r).sum())}"
                         for r in MAIN_RULES + OTHER_RULES))
    ts = pd.concat([runs(R, "runs_tsens_v3_*.csv").assign(cond="clean"),
                    runs(R, "runs_tsens_noise_v3_*.csv").assign(cond="noise")], ignore_index=True)
    hs = ts[ts.rule == "Hedge"].copy()
    if not hs.empty:
        hs["eta"] = hs.hyper.str.extract(r"eta=([0-9.eE+-]+)")[0].astype(float)
        L.append("    Hedge in the temperature sweep (lambda = 1): "
                 + "; ".join(f"{c}: {int((d.iters < 100).sum())} of {len(d)} stop early ("
                             + ", ".join(f"eta {e:g} {int((g.iters < 100).sum())}/{len(g)}" for e, g in d.groupby("eta")) + ")"
                             for c, d in hs.groupby("cond")))

    # 16. mean run time and iterations by lambda (clean runs of the main experiment, every rule)
    L.append("")
    v3 = runs(R, "runs_v3_*.csv")
    g = v3.groupby("lambda").agg(t=("time_s", "mean"), it=("iters", "mean"), n=("time_s", "size"))
    L.append("16. clean runs by lambda (13 rules, nine data sets, ten seeds): "
             + ", ".join(f"lambda {lam:g}: {r.t:.1f} s and {r.it:.0f} iterations on average ({int(r.n)} runs)"
                         for lam, r in g.iterrows()))

    # 17. statistics quoted in the text beside the Friedman test of tab_ranks.tex (same input tables)
    from scipy.stats import f as f_dist
    L.append("")
    control, original = "AGLMFW (ncut-selected)", "AGLMF (original)"
    main_text = [f"{r} (lambda=1)" for r in MAIN_RULES]
    for part, prefix, without in [("clean data", "v3", ["Power", "EntropyAdaptive"]),
                                  ("noise view", "noise_v3", ["EntropyAdaptive"])]:
        t = pd.read_csv(A / prefix / "acc_fixed_lambda.csv", index_col=0).dropna(axis=1)
        families = {"all": list(t.columns),
                    "without " + " and ".join(without): [c for c in t if c.split(" (")[0] not in without],
                    "main-text rules": main_text + [control, original]}
        for label, cols in families.items():
            chi2, p, _, _ = friedman_nemenyi(t[cols])
            n, k = len(t), len(cols)
            F = (n - 1) * chi2 / (n * (k - 1) - chi2)
            holm = [s.split() for s in holm_vs_control(t[cols], control)[1:]]
            keep = [" ".join(s) for s in holm if s[0] in ("AGLMF", "Uniform")]
            L.append(f"17. {part}, {label} ({k} methods): Friedman chi2 = {chi2:.1f}, p = {p:.4f}; F form "
                     f"{F:.3f}, p = {f_dist.sf(F, k - 1, (k - 1) * (n - 1)):.5f}; Holm: " + "; ".join(keep))
        L.append(f"    {part}: AGLMFW against AGLMF over the nine datasets, two-sided Wilcoxon signed-rank "
                 f"p = {wilcoxon(t[control], t[original]).pvalue:.4f}")
    en, an = runs(R, "runs_aglmfeqnoise_*.csv"), runs(R, "runs_aglmfnoise_*.csv")
    if not en.empty and not an.empty:
        less, more = [], []
        for ds in DATASETS:
            x, y = (d[d.dataset == ds].drop_duplicates(subset=["seed"]).set_index("seed")["ACC"].sort_index()
                    for d in (en, an))
            if paired_p(x, y, ds) < 0.05:
                (less if x.mean() < y.mean() else more).append(ds)
        L.append(f"    noise view: AGLMF-eq against the released AGLMF: less accurate on {len(less)} of 9 "
                 f"({', '.join(less)}), more accurate on {len(more)} ({', '.join(more)})")
    (out / "report.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print("wrote", out / "report.txt")


if __name__ == "__main__":
    main()
