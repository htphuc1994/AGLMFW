"""Robustness (appended noise view) and ablation (graph update off) analyses for the revision.

Model versions, identified by the tag prefixes of their result files in results_rev1/:
  sym  symmetric fidelity target, the submitted model       runs_grid_*, runs_noise_sym_*
  rn   row-normalised target                                 runs_rn_*, runs_noise_rn_*, runs_abl_rn_*
  v3   row-normalised target, shifted smoothing and per-view energy scaling
                                                             runs_v3_*, runs_noise_v3_*, runs_abl_v3_*
The original AGLMF: runs_aglmf_* (clean) and runs_aglmfnoise_* (with the noise view).
Label-free selections: analysis/<prefix>/ and analysis/noise_<prefix>/ from select_and_test.py.
Missing inputs are skipped, so the script also runs on partial results.

The noise view is the last entry of each run's alpha. As the datasets have different numbers of
views V, its weight is reported relative to the uniform share 1/(V+1): 1 means the rule treats the
noise view like any other view, 0 means the rule switches it off.

Usage (from the AGLMFW folder):  python3 analysis/noise_and_ablation.py [--prefix v3]
Outputs: results_rev1/analysis/robustness_<prefix>/, ablation_<prefix>/ and
         results_rev1/analysis/robustness_ablation_<prefix>.txt
"""
import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# No creation date in the saved PDFs: it would carry the local time zone into the anonymised
# copy of this repository, and the files stay byte-identical when their data do not change.
PDF_META = {"CreationDate": None}

RESULTS = Path(__file__).resolve().parents[1] / "results_rev1"
RULE_ORDER = ["Uniform", "InverseResidual", "Entropy", "EntropyAdaptive", "Tempered", "Power",
              "Dirichlet", "Hedge", "EntropyAdam", "UCB", "Sparsemax", "Entmax15", "Quadratic"]
VERSIONS = {"sym": ("symmetric (submitted)", "grid", "noise_sym"),
            "rn": ("row-normalised", "rn", "noise_rn"),
            "v3": ("corrected (v3)", "v3", "noise_v3")}


def read(pattern: str) -> pd.DataFrame:
    files = sorted(glob.glob(str(RESULTS / pattern)))
    frames = [pd.read_csv(f) for f in files]
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).drop_duplicates(subset=["dataset", "method", "rule", "lambda", "seed", "noiseView", "hyper"])


def with_noise_weight(d: pd.DataFrame) -> pd.DataFrame:
    a = d["alpha"].astype(str).str.split(";")
    d = d.assign(n_views=a.str.len(), w_noise=a.str[-1].astype(float))
    return d.assign(w_rel=d["w_noise"] * d["n_views"])       # weight / uniform share 1/(V+1)


def paired_p(x, y) -> float:
    """Two-sided Wilcoxon signed-rank p over seeds; seed s gives both runs the same warm start."""
    d = np.asarray(x, float) - np.asarray(y, float)
    if len(d) < 5 or np.allclose(d, 0):
        return np.nan
    return float(stats.wilcoxon(d).pvalue)


def by_rule(t: pd.DataFrame) -> pd.DataFrame:
    t = t.reindex([r for r in RULE_ORDER if r in t.index])
    t["mean"] = t.mean(axis=1)
    return t


def fmt(t: pd.DataFrame, digits: int = 3) -> str:
    return t.to_string(float_format=lambda x: f"{x:.{digits}f}")


def robustness(prefix: str, report: list) -> None:
    out = RESULTS / "analysis" / f"robustness_{prefix}"
    out.mkdir(parents=True, exist_ok=True)
    label, clean_tag, noise_tag = VERSIONS[prefix]
    clean, noisy = read(f"runs_{clean_tag}_*.csv"), read(f"runs_{noise_tag}_*.csv")
    if noisy.empty:
        report.append(f"robustness: no runs_{noise_tag}_* files yet")
        return
    noisy = with_noise_weight(noisy)
    report.append("=" * 100 + f"\nROBUSTNESS, {label}: a 100-dimensional pure-noise view appended last\n")

    for lam in sorted(noisy["lambda"].unique()):
        if lam not in (1.0, 10.0, 0.01):
            continue
        g = noisy[noisy["lambda"] == lam]
        t = by_rule(g.pivot_table(index="rule", columns="dataset", values="w_rel", aggfunc="mean"))
        t.to_csv(out / f"noise_weight_rel_lam{lam:g}.csv")
        report += [f"Noise-view weight / uniform share, lambda = {lam:g}", fmt(t, 2), ""]

    key = ["dataset", "rule", "lambda", "seed"]
    m = clean.merge(noisy[key + ["ACC"]], on=key, suffixes=("_clean", "_noise"))
    if not m.empty:
        m["drop"] = m["ACC_clean"] - m["ACC_noise"]
        for lam in (1.0, 10.0):
            g = m[m["lambda"] == lam]
            if g.empty:
                continue
            t = by_rule(g.pivot_table(index="rule", columns="dataset", values="drop", aggfunc="mean"))
            t.to_csv(out / f"acc_drop_lam{lam:g}.csv")
            report += [f"ACC lost to the noise view (clean minus noisy), lambda = {lam:g}", fmt(t), ""]

    # the three model versions side by side, at lambda = 1 (present in every version's grid).
    # Each rule is averaged over the datasets that every version has for it, so the versions
    # are compared on the same datasets even while some runs are still incomplete.
    per_version = {}
    for lab, _, ntag in VERSIONS.values():
        d = read(f"runs_{ntag}_*.csv")
        if d.empty:
            continue
        d = with_noise_weight(d)
        d = d[d["lambda"] == 1.0]
        per_version[lab] = d.groupby(["rule", "dataset"])[["w_rel", "ACC"]].mean()
    if per_version:
        rules_all = [r for r in RULE_ORDER
                     if all(r in g.index.get_level_values("rule") for g in per_version.values())]
        cols_w, cols_acc, n_common = {}, {}, {}
        for r in rules_all:
            common = set.intersection(*[set(g.loc[r].index) for g in per_version.values()])
            n_common[r] = len(common)
            for lab, g in per_version.items():
                sub = g.loc[r].loc[sorted(common)]
                cols_w.setdefault(lab, {})[r] = sub["w_rel"].mean()
                cols_acc.setdefault(lab, {})[r] = sub["ACC"].mean()
        tw = pd.DataFrame(cols_w).reindex(rules_all)
        ta = pd.DataFrame(cols_acc).reindex(rules_all)
        tw["datasets"] = pd.Series(n_common)
        ta["datasets"] = pd.Series(n_common)
        tw.to_csv(out / "versions_noise_weight_lam1.csv")
        ta.to_csv(out / "versions_noise_acc_lam1.csv")
        report += ["Model versions with the noise view, lambda = 1: mean noise-view weight / uniform share "
                   "(each rule over the datasets every version has for it)", fmt(tw, 2), "",
                   "Model versions with the noise view, lambda = 1: mean ACC (same datasets)", fmt(ta), ""]
        rules = list(tw.index)
        fig, ax = plt.subplots(figsize=(7.5, 3.2))
        x = np.arange(len(rules))
        labs = [c for c in tw.columns if not c.endswith("datasets")]
        width = 0.8 / len(labs)
        shades = ["0.75", "0.45", "0.1"][-len(labs):]
        for i, c in enumerate(labs):
            ax.bar(x - 0.4 + width * (i + 0.5), tw[c].to_numpy(dtype=float), width, label=c, color=shades[i])
        ax.axhline(1.0, color="black", lw=0.8, ls="--")
        ax.text(len(rules) - 0.5, 1.03, "uniform share", ha="right", va="bottom", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(rules, rotation=40, ha="right", fontsize=8)
        ax.set_ylabel("noise-view weight / (1/(V+1))", fontsize=8)
        ax.tick_params(axis="y", labelsize=8)
        ax.legend(fontsize=8, frameon=False)
        fig.tight_layout()
        fig.savefig(out / "noise_weight_versions_lam1.pdf", metadata=PDF_META)
        plt.close(fig)

    rows = {}
    for tag, cond in ((clean_tag, "clean"), (noise_tag, "noise")):
        f = RESULTS / "analysis" / tag / "selection.csv"
        if f.exists():
            s = pd.read_csv(f).set_index("dataset")
            rows[f"AGLMFW Ncut-selected ({cond})"] = s["ncut_ACC"]
            rows[f"oracle ({cond})"] = s["oracle_ACC"]
    for tag, cond in ((clean_tag, "clean"), (noise_tag, "noise")):
        d = read(f"runs_{tag}_*.csv")
        if not d.empty:
            u = d[(d["rule"] == "Uniform") & (d["lambda"] == 1.0)]
            rows[f"Uniform lambda=1 ({cond})"] = u.groupby("dataset")["ACC"].mean()
    base, base_noise = read("runs_aglmf_*.csv"), read("runs_aglmfnoise_*.csv")
    if not base.empty:
        rows["AGLMF original (clean)"] = base.groupby("dataset")["ACC"].mean()
    if not base_noise.empty:
        rows["AGLMF original (noise)"] = base_noise.groupby("dataset")["ACC"].mean()
        rows["AGLMF seeds with noise"] = base_noise.groupby("dataset").size().astype(float)
    if rows:
        t = pd.DataFrame(rows)
        acc_rows = [c for c in t.columns if not c.startswith("AGLMF seeds")]
        complete = t[acc_rows].dropna().index
        t.loc["mean"] = t.loc[complete].mean()
        t.T.to_csv(out / "selected_clean_vs_noise.csv")
        note = ("mean over all datasets" if len(complete) == len(t) - 1 else
                f"mean over the {len(complete)} datasets with every row present "
                f"(missing: {', '.join(sorted(set(t.index[:-1]) - set(complete)))})")
        report += ["Mean ACC on clean data and with the noise view (AGLMFW selected by Ncut, no labels); "
                   + note, fmt(t.T), ""]


def ablation(prefix: str, report: list) -> None:
    out = RESULTS / "analysis" / f"ablation_{prefix}"
    out.mkdir(parents=True, exist_ok=True)
    on, off = read(f"runs_{VERSIONS[prefix][1]}_*.csv"), read(f"runs_abl_{prefix}_*.csv")
    if off.empty or on.empty:
        report.append(f"ablation: no runs_abl_{prefix}_* files yet")
        return
    report.append("=" * 100 + f"\nABLATION, {VERSIONS[prefix][0]}: graph update on vs off "
                  f"(off was run at lambda = {', '.join(f'{x:g}' for x in sorted(off['lambda'].unique()))})\n")
    key = ["dataset", "rule", "seed"]
    t_off = off.pivot_table(index="rule", columns="dataset", values="ACC", aggfunc="mean")
    summary = {"off": by_rule(t_off)["mean"]}
    wins = {}
    for lam in sorted(on["lambda"].unique()):
        m = on[on["lambda"] == lam][key + ["ACC"]].merge(off[key + ["ACC"]], on=key, suffixes=("_on", "_off"))
        t_on = m.pivot_table(index="rule", columns="dataset", values="ACC_on", aggfunc="mean")
        summary[f"on, lambda={lam:g}"] = by_rule(t_on)["mean"]
        diff = (t_on - m.pivot_table(index="rule", columns="dataset", values="ACC_off", aggfunc="mean"))
        p = m.groupby(["rule", "dataset"]).apply(lambda g: paired_p(g["ACC_on"], g["ACC_off"]),
                                                 include_groups=False).unstack()
        w = ((diff > 0) & (p < 0.05)).sum().sum()
        l_ = ((diff < 0) & (p < 0.05)).sum().sum()
        wins[f"on, lambda={lam:g}"] = f"{w} better, {l_} worse of {diff.size}"
        by_rule(diff).to_csv(out / f"on_minus_off_lam{lam:g}.csv")
    t = pd.DataFrame(summary)
    t.to_csv(out / "acc_on_vs_off_by_rule.csv")
    report += ["Mean ACC over datasets: graph update off, and on at each lambda", fmt(t), "",
               "Rule x dataset cells where the update changes ACC significantly (paired Wilcoxon over "
               "seeds, p < 0.05):"] + [f"  {k}: {v}" for k, v in wins.items()] + [""]

    base = read("runs_aglmf_*.csv")
    crit = RESULTS / "analysis" / VERSIONS[prefix][1] / "summary_with_criteria.csv"
    if base.empty or not crit.exists():
        return
    sc = pd.read_csv(crit)
    sc = sc[~sc["degenerate"]]
    best_rule = t.drop(index=["Uniform", "InverseResidual", "mean"], errors="ignore").max(axis=1).idxmax()
    tab = {"AGLMF original": base.groupby("dataset")["ACC"].mean()}
    for rule in ("Uniform", "InverseResidual", best_rule):
        tab[f"{rule}, update off"] = t_off.loc[rule]
        g = sc[sc["rule"] == rule]
        pick = g.loc[g.groupby("dataset")["ncut"].idxmin()].set_index("dataset")
        tab[f"{rule}, update on (Ncut lambda)"] = pick["ACC_mean"]
        tab[f"{rule}, Ncut lambda"] = pick["lambda"]
    tab = pd.DataFrame(tab)
    tab.loc["mean"] = tab.mean()
    tab.loc["mean", [c for c in tab.columns if c.endswith("Ncut lambda")]] = np.nan
    tab.T.to_csv(out / "ablation_table.csv")
    report += ["Ablation table (ACC): the original AGLMF, and weighting rules with the graph update off or on "
               "(on: lambda chosen per dataset by Ncut, no labels)", fmt(tab.T), ""]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="v3", choices=["rn", "v3"])
    args = ap.parse_args()
    report: list = []
    robustness(args.prefix, report)
    ablation(args.prefix, report)
    text = "\n".join(report) + "\n"
    (RESULTS / "analysis" / f"robustness_ablation_{args.prefix}.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
