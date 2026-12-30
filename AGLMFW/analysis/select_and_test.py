"""Label-free configuration selection, significance tests and tables for the revision.

Reads results_rev1/runs_<prefix>_*.csv and labels_<prefix>_*.csv (one file per dataset),
runs_<baseline>_*.csv for the original AGLMF (baseline 'aglmf', or 'aglmfnoise' for the runs with
an appended noise view), and the cached input graphs in results_rev1/cache/ (the noise-view
caches for runs with noiseView = 1, so the criteria see the same views as the method did).

Label-free criteria, computed for every (dataset, rule, lambda) over the seeds:
  stability   mean pairwise NMI between the partitions of different seeds (higher is better);
  ncut        normalised cut of each partition on the uniform average of the input view graphs,
              averaged over seeds (lower is better);
  ncut_alpha  the same on the run's own alpha-weighted input graph (lower is better).
For both Ncut criteria an empty cluster counts as fully cut (adds 1), so merging clusters is
never rewarded. Configurations whose partitions use fewer than half of the k clusters (on
average) are treated as degenerate and are never selected. Ties, which arise when rules give
identical partitions, go to uniform weights or a rule of Proposition 3.1 (the rules covered by the
descent guarantee of Proposition 3.2), then to the first rule name in alphabetical order, then to
the smallest lambda.

Usage (from the AGLMFW folder):
    python3 analysis/select_and_test.py --prefix rn [--criterion ncut]
    python3 analysis/select_and_test.py --prefix noise_rn --baseline aglmfnoise
Outputs: results_rev1/analysis/<prefix>/
"""
import argparse
import glob
import itertools
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats
from scipy.io import loadmat

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paired_test import paired_p  # noqa: E402

# No creation date in the saved PDFs: it would carry the local time zone into the anonymised
# copy of this repository, and the files stay byte-identical when their data do not change.
PDF_META = {"CreationDate": None}

METRICS = ["ACC", "NMI", "Purity", "Fscore", "Precision", "ARI"]
CRITERIA = {"stability": "max", "ncut": "min", "ncut_alpha": "min"}


def nmi(a: np.ndarray, b: np.ndarray) -> float:
    """NMI with arithmetic normalisation, 2 I(a;b) / (H(a) + H(b)), as defined in the paper and
    computed by ClusteringMeasure/compute_nmi.m."""
    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    c = np.zeros((ai.max() + 1, bi.max() + 1))
    np.add.at(c, (ai, bi), 1)
    p = c / c.sum()
    pa, pb = p.sum(1), p.sum(0)
    nz = p > 0
    mi = float((p[nz] * np.log(p[nz] / np.outer(pa, pb)[nz])).sum())
    ha = float(-(pa[pa > 0] * np.log(pa[pa > 0])).sum())
    hb = float(-(pb[pb > 0] * np.log(pb[pb > 0])).sum())
    return 2 * mi / (ha + hb) if ha > 0 and hb > 0 else 0.0


def ncut(W, labels: np.ndarray, k: int) -> float:
    """sum over clusters of cut(C, rest) / vol(C) on a symmetric graph W; each empty cluster adds 1."""
    _, li = np.unique(labels, return_inverse=True)
    n, kf = len(li), int(li.max()) + 1
    Y = sp.csr_matrix((np.ones(n), (np.arange(n), li)), shape=(n, kf))
    vol = Y.T @ np.asarray(W.sum(axis=1)).ravel()
    within = (Y.T @ W @ Y).diagonal()
    safe = np.where(vol > 0, vol, 1.0)
    term = np.where(vol > 0, (vol - within) / safe, 1.0)
    return float(term.sum() + max(k - kf, 0))


def parse_alpha(s) -> np.ndarray | None:
    if not isinstance(s, str) or not s:
        return None
    return np.array([float(x) for x in s.replace(" ", ";").split(";") if x])


def first_rows(d: pd.DataFrame, source: str) -> pd.DataFrame:
    """The first row of every configuration. A configuration can appear twice when a job is split across
    processes; runs are deterministic, so a difference means that new runs were appended to stored ones."""
    run = ["dataset", "method", "rule", "lambda", "seed", "noiseView"]
    key = run + ["hyper"]
    same = d.groupby(key if "tsens" in source else run, dropna=False)["ACC"]   # a sweep varies the options
    n = int((same.nunique(dropna=False) > 1).sum())
    if n:
        print(f"warning: {source}: {n} configurations appear twice with different ACC; the first row of each is used",
              file=sys.stderr)
    return d.drop_duplicates(subset=key)


def read_many(results: Path, pattern: str) -> pd.DataFrame:
    files = sorted(glob.glob(str(results / pattern)))
    frames = [f for f in (pd.read_csv(x) for x in files) if not f.empty]
    if not frames:
        return pd.DataFrame()
    return first_rows(pd.concat(frames, ignore_index=True), pattern)


def read_labels(labels_files: list) -> pd.DataFrame:
    if not labels_files:
        sys.exit("no partitions (labels_*.csv) of these runs: they are not in the repository; repeat the experiments first")
    rows = []
    for f in labels_files:
        with open(f) as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = line.rstrip("\n").split(",")
                rows.append({"dataset": r[0], "rule": r[2], "lambda": float(r[3]), "seed": int(r[4]),
                             "labels": np.array([int(x) for x in r[7].split(";") if x])})
    return pd.DataFrame(rows).drop_duplicates(subset=["dataset", "rule", "lambda", "seed"])


def criteria_table(lab: pd.DataFrame, runs: pd.DataFrame, results: Path, k_of: dict) -> pd.DataFrame:
    rows = []
    for ds, g in lab.groupby("dataset"):
        r = runs[runs["dataset"] == ds]
        noise = int(r["noiseView"].iloc[0])
        cfile = results / "cache" / f"{ds}_noise{noise}.mat"
        if not cfile.exists():                               # large data: sparse-path cache
            cfile = results / "cache" / f"{ds}_noise{noise}_sparse.mat"
        cache = loadmat(str(cfile))
        graphs = [sp.csr_matrix(x) for x in cache["SsSparse"].ravel()]
        w_uni = sum(graphs) / len(graphs)
        k = k_of[ds]
        alpha_of = {(a, float(b), int(c)): d for a, b, c, d in zip(r["rule"], r["lambda"], r["seed"], r["alpha"])}
        for (rule, lam), gg in g.groupby(["rule", "lambda"]):
            parts = list(gg["labels"])
            nc, nca = [], []
            for seed, labs in zip(gg["seed"], parts):
                nc.append(ncut(w_uni, labs, k))
                a = parse_alpha(alpha_of.get((rule, float(lam), int(seed))))
                if a is not None and len(a) == len(graphs):
                    nca.append(ncut(sum(ai * gi for ai, gi in zip(a, graphs)), labs, k))
            pair = [nmi(x, y) for x, y in itertools.combinations(parts, 2)]
            rows.append({"dataset": ds, "rule": rule, "lambda": float(lam),
                         "stability": float(np.mean(pair)) if pair else np.nan,
                         "ncut": float(np.mean(nc)),
                         "ncut_alpha": float(np.mean(nca)) if nca else np.nan,
                         "clusters_found": float(np.mean([len(np.unique(x)) for x in parts])),
                         "k": k, "n_seeds": len(parts)})
    st = pd.DataFrame(rows)
    st["degenerate"] = st["clusters_found"] < 0.5 * st["k"]
    return st


# Uniform weights and the rules of Proposition 3.1: the rules that the descent guarantee of
# Proposition 3.2 covers. They win ties in a label-free criterion (see pick).
COVERED = ["Uniform", "Entropy", "Quadratic", "Sparsemax", "Entmax15"]


def pick(g: pd.DataFrame, crit: str):
    """The configuration a label-free criterion selects (None if it cannot select one).

    Rules that give identical partitions have equal criteria (to rounding). Such ties go to a
    covered rule (COVERED), then to the first rule name in alphabetical order, then to the
    smallest lambda, so the choice does not depend on the order of the rows."""
    ok = g[~g["degenerate"]].dropna(subset=[crit])
    if ok.empty:
        return None
    best = ok[crit].max() if CRITERIA[crit] == "max" else ok[crit].min()
    tied = ok[np.isclose(ok[crit], best, rtol=1e-9, atol=0.0)]
    order = tied.assign(_uncovered=~tied["rule"].isin(COVERED)).sort_values(["_uncovered", "rule", "lambda"])
    return ok.loc[order.index[0]]


def agreement(g: pd.DataFrame, crit: str) -> float:
    """Spearman correlation between the criterion (signed so that larger = preferred) and mean ACC."""
    ok = g[~g["degenerate"]].dropna(subset=[crit])
    if len(ok) < 3:
        return np.nan
    score = ok[crit] if CRITERIA[crit] == "max" else -ok[crit]
    return float(stats.spearmanr(score, ok["ACC_mean"]).correlation)


RANK_DECIMALS = 5


def tie_aware(table: pd.DataFrame) -> pd.DataFrame:
    """Accuracies rounded to RANK_DECIMALS before ranking. Each run's ACC is a count of correct
    samples divided by n, stored with six decimals, so two methods with the same total count can
    still differ in the seventh decimal of their mean; rounding lets them share an average rank, as
    they do when the ranks are recomputed from a printed table. Six decimals still split one pair."""
    return table.round(RANK_DECIMALS)


def friedman_nemenyi(table: pd.DataFrame, alpha: float = 0.05):
    table = tie_aware(table)
    n_data, k = table.shape
    ranks = table.rank(axis=1, ascending=False)
    avg = ranks.mean().sort_values()
    chi2, p = stats.friedmanchisquare(*[table[c].values for c in table.columns])
    q = float(stats.studentized_range.ppf(1 - alpha, k, np.inf)) / math.sqrt(2)
    cd = q * math.sqrt(k * (k + 1) / (6.0 * n_data))
    return float(chi2), float(p), float(cd), avg


def holm_vs_control(table: pd.DataFrame, control: str, alpha: float = 0.05) -> list:
    """Friedman post-hoc test of every method against one control: z test on the average ranks with
    Holm's step-down correction (Demsar 2006, Sec. 3.2.2), more powerful than all-pairs Nemenyi."""
    n_data, k = table.shape
    avg = tie_aware(table).rank(axis=1, ascending=False).mean()
    se = math.sqrt(k * (k + 1) / (6.0 * n_data))
    others = [c for c in table.columns if c != control]
    pval = {c: float(2 * stats.norm.sf(abs(avg[c] - avg[control]) / se)) for c in others}
    lines, rejecting = [f"Holm post-hoc against {control} (alpha = {alpha})"], True
    for i, c in enumerate(sorted(others, key=lambda c: pval[c])):
        threshold = alpha / (len(others) - i)
        rejecting = rejecting and pval[c] <= threshold
        lines.append(f"  {c:36s} rank difference {avg[c] - avg[control]:+.2f}  p = {pval[c]:.3g}  "
                     f"threshold {threshold:.4f}  {'significant' if rejecting else 'not significant'}")
    return lines


def cd_diagram(avg: pd.Series, cd: float, path: Path) -> None:
    k = len(avg)
    fig, ax = plt.subplots(figsize=(8, 0.35 * k + 1.2))
    ax.set_xlim(0.5, k + 0.5)
    ax.set_ylim(-1, k + 1.4)
    ax.hlines(k, 1, k, color="black", lw=1)
    for r in range(1, k + 1):
        ax.vlines(r, k - 0.15, k + 0.15, color="black", lw=1)
        ax.text(r, k + 0.35, str(r), ha="center", fontsize=8)
    for i, (name, r) in enumerate(avg.items()):
        y = k - 1 - i
        ax.plot([r, r], [y, k], color="0.4", lw=0.8)
        ax.text(r + 0.08, y, f"{name} ({r:.2f})", va="center", fontsize=8)
    ax.hlines(k + 0.9, 1, 1 + cd, color="black", lw=2)
    ax.text(1 + cd / 2, k + 1.1, f"CD = {cd:.2f}", ha="center", fontsize=8)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, metadata=PDF_META)
    plt.close(fig)


def friedman_block(table: pd.DataFrame, title: str, out: Path, stem: str, control=None) -> list:
    table = table.dropna(axis=1)
    if table.shape[0] < 3 or table.shape[1] < 3:
        return [f"\n{title}: not enough complete columns"]
    chi2, p, cd, avg = friedman_nemenyi(table)
    lines = [f"\n{title}\nFriedman over {table.shape[0]} datasets, {table.shape[1]} methods: "
             f"chi2 = {chi2:.2f}, p = {p:.3g}; Nemenyi CD = {cd:.2f}"]
    lines += [f"  {n:36s} average rank {r:.2f}" for n, r in avg.items()]
    if control in table.columns:
        lines += holm_vs_control(table, control)
    cd_diagram(avg, cd, out / f"cd_{stem}.pdf")
    table.to_csv(out / f"acc_{stem}.csv")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="grid")
    ap.add_argument("--criterion", default="ncut", choices=list(CRITERIA))
    ap.add_argument("--baseline", default="aglmf", help="tag stem of the original AGLMF runs")
    ap.add_argument("--results", default=str(Path(__file__).resolve().parents[1] / "results_rev1"))
    args = ap.parse_args()
    results = Path(args.results)
    out = results / "analysis" / args.prefix
    out.mkdir(parents=True, exist_ok=True)

    runs = read_many(results, f"runs_{args.prefix}_*.csv")
    base = read_many(results, f"runs_{args.baseline}_*.csv")
    if base.empty:
        base = pd.DataFrame(columns=runs.columns)
    data_dir = Path(__file__).resolve().parents[2] / "datasets"
    k_of = {}
    for ds in runs["dataset"].unique():                      # k = number of true classes
        m = loadmat(str(data_dir / f"{ds}.mat"))
        y = m["gt"] if "gt" in m else m["Y"]
        k_of[ds] = len(np.unique(y))
    lab = read_labels(sorted(glob.glob(str(results / f"labels_{args.prefix}_*.csv"))))

    summ = runs.groupby(["dataset", "rule", "lambda"])[METRICS].agg(["mean", "std"])
    summ.columns = [f"{m}_{s}" for m, s in summ.columns]
    summ = summ.reset_index()
    st = criteria_table(lab, runs, results, k_of)
    full = summ.merge(st, on=["dataset", "rule", "lambda"], how="left")
    full.to_csv(out / "summary_with_criteria.csv", index=False)

    report = [f"runs: {len(runs)} AGLMFW + {len(base)} AGLMF; datasets: {runs['dataset'].nunique()}",
              "AGLMFW runs per dataset: " + ", ".join(f"{d} {n}" for d, n in runs.groupby('dataset').size().items()),
              "AGLMF runs per dataset:  " + ", ".join(f"{d} {n}" for d, n in base.groupby('dataset').size().items()),
              f"primary criterion: {args.criterion}"]

    sel_rows, corr_rows = [], []
    for ds, g in full.groupby("dataset"):
        oracle = g.loc[g["ACC_mean"].idxmax()]
        uni1 = g[(g["rule"] == "Uniform") & (g["lambda"] == 1.0)]
        b = base[base["dataset"] == ds]["ACC"]
        row = {"dataset": ds,
               "AGLMF": b.mean() if len(b) else np.nan, "AGLMF_SD": b.std() if len(b) else np.nan,
               "Uniform_lam1": float(uni1["ACC_mean"].iloc[0]) if len(uni1) else np.nan}
        corr = {"dataset": ds}
        for crit in CRITERIA:
            c = pick(g, crit)
            row[f"{crit}_ACC"] = c["ACC_mean"] if c is not None else np.nan
            row[f"{crit}_choice"] = f"{c['rule']} lam={c['lambda']:g}" if c is not None else ""
            corr[crit] = agreement(g, crit)
        c = pick(g, args.criterion)            # paired comparison with AGLMF over the seeds
        if c is not None and len(b):
            mine = runs[(runs["dataset"] == ds) & (runs["rule"] == c["rule"])
                        & (runs["lambda"] == c["lambda"])][["seed", "ACC"]]
            pair = mine.merge(base[base["dataset"] == ds][["seed", "ACC"]], on="seed", suffixes=("", "_b"))
            row["vs_AGLMF_diff"] = float((pair["ACC"] - pair["ACC_b"]).mean())
            row["vs_AGLMF_p"] = paired_p(pair["ACC"], pair["ACC_b"], ds)
            row["vs_AGLMF_pairs"] = len(pair)
        row["oracle_ACC"] = oracle["ACC_mean"]
        row["oracle_choice"] = f"{oracle['rule']} lam={oracle['lambda']:g}"
        sel_rows.append(row)
        corr_rows.append(corr)
    sel = pd.DataFrame(sel_rows)
    corr = pd.DataFrame(corr_rows)
    sel.to_csv(out / "selection.csv", index=False)
    corr.to_csv(out / "criterion_vs_acc_spearman.csv", index=False)
    fmt = lambda x: f"{x:.4f}"
    report += ["\nMean ACC: original AGLMF, uniform weights at lambda=1, each criterion's choice, oracle",
               sel[["dataset", "AGLMF", "AGLMF_SD", "Uniform_lam1"] + [f"{c}_ACC" for c in CRITERIA]
                   + ["oracle_ACC"]].to_string(index=False, float_format=fmt),
               "\nConfigurations chosen",
               sel[["dataset"] + [f"{c}_choice" for c in CRITERIA] + ["oracle_choice"]].to_string(index=False),
               "\nSpearman correlation between each criterion and mean ACC across configurations "
               "(positive = the criterion prefers more accurate configurations)",
               corr.to_string(index=False, float_format=fmt),
               "mean over datasets: " + ", ".join(f"{c} {corr[c].mean():.3f}" for c in CRITERIA)]
    if "vs_AGLMF_p" in sel:
        v = sel.dropna(subset=["vs_AGLMF_p"])
        wins = int(((v["vs_AGLMF_diff"] > 0) & (v["vs_AGLMF_p"] < 0.05)).sum())
        losses = int(((v["vs_AGLMF_diff"] < 0) & (v["vs_AGLMF_p"] < 0.05)).sum())
        report += [f"\nAGLMFW ({args.criterion}-selected) minus the original AGLMF, paired over seeds "
                   "(two-sided Wilcoxon signed-rank)",
                   sel[["dataset", "vs_AGLMF_diff", "vs_AGLMF_p", "vs_AGLMF_pairs"]]
                   .to_string(index=False, float_format=lambda x: f"{x:.4g}"),
                   f"significant at 0.05: {wins} wins, {losses} losses, {len(sel) - wins - losses} no difference"]

    # A: every rule at the fixed default lambda = 1, the original AGLMF and the label-free AGLMFW
    rules = sorted(runs["rule"].unique())
    tab_a = pd.DataFrame({"AGLMF (original)": sel.set_index("dataset")["AGLMF"],
                          f"AGLMFW ({args.criterion}-selected)": sel.set_index("dataset")[f"{args.criterion}_ACC"]})
    for rule in rules:
        tab_a[f"{rule} (lambda=1)"] = full[(full["rule"] == rule) & (full["lambda"] == 1.0)] \
            .set_index("dataset")["ACC_mean"]
    report += friedman_block(tab_a, "A. Rules at lambda = 1", out, "fixed_lambda",
                             control=f"AGLMFW ({args.criterion}-selected)")

    # B: every rule with lambda chosen per dataset by the primary criterion (no labels used)
    tab_b = pd.DataFrame({"AGLMF (original)": sel.set_index("dataset")["AGLMF"]})
    for rule in rules:
        picks = {}
        for ds, g in full[full["rule"] == rule].groupby("dataset"):
            c = pick(g, args.criterion)
            if c is not None:
                picks[ds] = c["ACC_mean"]
        tab_b[f"{rule} ({args.criterion} lambda)"] = pd.Series(picks)
    report += friedman_block(tab_b, f"B. Rules with lambda chosen by {args.criterion}", out, "selected_lambda")

    (out / "report.txt").write_text("\n".join(report) + "\n")
    print("\n".join(report))
    print(f"\noutputs in {out}")


if __name__ == "__main__":
    main()
