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
  8. how many Hedge runs reach the iteration cap.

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
from select_and_test import friedman_nemenyi  # noqa: E402

GUARANTEED = ["Uniform", "Entropy", "Quadratic", "Sparsemax", "Entmax15"]   # Proposition 3.2
LABEL_COLS = ["dataset", "method", "rule", "lambda", "seed", "noiseView", "hyper", "labels"]


def labels(R: Path, pattern: str) -> pd.DataFrame:
    files = sorted(glob.glob(str(R / pattern)))
    if not files:
        return pd.DataFrame(columns=LABEL_COLS)
    d = pd.concat([pd.read_csv(f, header=None, names=LABEL_COLS) for f in files], ignore_index=True)
    return d.drop_duplicates(subset=["dataset", "rule", "lambda", "seed", "noiseView"])


def select(summary: pd.DataFrame, rules=None) -> pd.DataFrame:
    """The configuration with the smallest normalised cut among the non-degenerate ones (Algorithm 3.2)."""
    s = summary[~summary["degenerate"].astype(bool)]
    if rules is not None:
        s = s[s.rule.isin(rules)]
    return s.loc[s.groupby("dataset")["ncut"].idxmin(), ["dataset", "rule", "lambda", "ACC_mean"]].set_index(
        "dataset")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(Path(__file__).resolve().parents[1] / "results_rev1"))
    args = ap.parse_args()
    R = Path(args.results)
    A = R / "analysis"
    out = A / "supplementary"
    out.mkdir(parents=True, exist_ok=True)
    L = []

    # 1. fixed configurations against the compared methods (same inputs as Table 13)
    M = method_runs(R, A)
    others = [m for m in ["AGLMF"] + BASE if m in M and len(M[m]) == len(DATASETS)]
    acc = pd.DataFrame({m: {ds: M[m][ds]["ACC"].mean() for ds in DATASETS} for m in others})
    v3 = runs(R, "runs_v3_*.csv")
    v3 = v3[v3["noiseView"] == 0]
    L.append("1. Average rank among the 11 methods (Table 13 inputs) with AGLMFW fixed in advance")
    t = acc.copy()
    t["AGLMFW"] = {ds: M["AGLMFW"][ds]["ACC"].mean() for ds in DATASETS}
    avg = friedman_nemenyi(t)[3]
    L.append(f"   label-free choice (Table 13): rank {avg['AGLMFW']:.2f}, place "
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
    (out / "report.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print("wrote", out / "report.txt")


if __name__ == "__main__":
    main()
