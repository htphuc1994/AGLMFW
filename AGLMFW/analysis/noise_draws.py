"""The robustness experiment with other draws of the appended noise view.

The tables and figures of the manuscript use one draw of the noise view, rng(12345). run_noise_draws.sh
repeats the experiment with five more draws, rng(12346) to rng(12350), into results_rev1/noise_draws/<draw>/.
This script analyses each draw like the main experiment (select_and_test.py: the configuration chosen by Ncut
among the 65 of the 13 rules and five lambdas, the Friedman test over 15 entries, Holm's correction) and
compares the draws, the one of the manuscript included. If the partitions (labels_*.csv, not in the repository)
are missing or incomplete, it reads the stored outputs of select_and_test.py instead.

It repeats the tests with the runs of AGLMFW that use Octave's SVD driver gejsv in place of gesvd
(runs_noise_gejsv_<dataset>.csv). They exist where the first H-update empties a cluster, so that the F-update has
no unique solution: on CESC in every draw, and on 3sources in draw 12347 (one seed).

Writes results_rev1/analysis/noise_draws/:
    draws.csv      one row per draw: mean ACC and average rank of AGLMFW and AGLMF, tests, on how many datasets AGLMFW
                   is significantly more or less accurate (p < 0.05, paired over the seeds), accuracy lost, and for
                   the label-free choice: how many choices differ from the manuscript's draw, how many fall on a rule
                   without the descent guarantee, and what restricting it to the covered rules changes, in points
    datasets.csv   draw x dataset: chosen configuration, both accuracies, difference and paired p-value
    gejsv.csv      one row per draw: the same tests with the SVD driver gejsv, and AGLMFW against AGLMF on CESC
    rules.csv      draw x rule at lambda = 1: weight alpha (mean and largest over the datasets) and influence w (mean)
                   of the noise view as multiples of its uniform share, how far w exceeds its value under uniform
                   weights (largest over the datasets), and the accuracy lost to the noise view
    report.txt     these tables, and the tests on the accuracies averaged over the draws

    python3 analysis/noise_draws.py
"""
import glob
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from noise_influence import DATASETS, energies  # noqa: E402
from select_and_test import COVERED, first_rows, friedman_nemenyi, pick  # noqa: E402

RESULTS = HERE.parent / "results_rev1"
STORED = 12345                                    # the draw of the manuscript, in results_rev1/ itself
OURS, AGLMF = "AGLMFW (ncut-selected)", "AGLMF (original)"
SAMPLES = pd.Series({"3sources": 169, "BRCA": 398, "CESC": 124, "COIL20": 1440, "NGs": 500, "NUS": 2400,
                     "ORL": 400, "Scene": 2688, "Yale": 165})
MAIN_RULES = ["Uniform", "InverseResidual", "Entropy", "Quadratic", "Sparsemax", "Entmax15", "Hedge"]


def runs(folder: Path, tag: str) -> pd.DataFrame:
    """All runs of the nine datasets with this tag."""
    files = [f for ds in DATASETS for f in sorted(glob.glob(str(folder / f"runs_{tag}_{ds}*.csv")))]
    return first_rows(pd.concat([pd.read_csv(f) for f in files], ignore_index=True), tag)


def tests(tables: list) -> dict:
    """Friedman test over all entries, and the comparison of AGLMFW with AGLMF after Holm's correction, on the
    accuracies averaged over the draws given. The ranks use the number of correct samples over all seeds and
    draws, a whole number, so equal accuracies share their rank."""
    correct = sum(t.mul(10 * SAMPLES, axis=0).round() for t in tables)
    table = correct.div(10 * len(tables) * SAMPLES, axis=0)
    n, k = table.shape
    chi2, p, _, rank = friedman_nemenyi(correct)
    se = math.sqrt(k * (k + 1) / (6.0 * n))
    pval = {c: float(2 * stats.norm.sf(abs(rank[c] - rank[OURS]) / se)) for c in table.columns if c != OURS}
    rejected, going = [], True
    for i, c in enumerate(sorted(pval, key=pval.get)):
        going = going and pval[c] <= 0.05 / (len(pval) - i)
        if going:
            rejected.append(c)
    d = table[OURS] - table[AGLMF]
    return {"ACC_AGLMFW": table[OURS].mean(), "ACC_AGLMF": table[AGLMF].mean(), "points": 100 * d.mean(),
            "rank_AGLMFW": rank[OURS], "rank_AGLMF": rank[AGLMF], "best_rank": rank.idxmin(), "friedman_p": p,
            "friedman_F_p": float(stats.f.sf((n - 1) * chi2 / (n * (k - 1) - chi2), k - 1, (k - 1) * (n - 1))),
            "p_AGLMF": pval[AGLMF], "holm_AGLMF": AGLMF in rejected, "holm_rejected": len(rejected),
            "wilcoxon_p": float(stats.wilcoxon(d.round(9), method=stats.PermutationMethod()).pvalue)}


def rule_table(folder: Path, clean: pd.DataFrame) -> pd.DataFrame:
    """Weight and influence of the noise view, and the accuracy it costs, for every rule at lambda = 1."""
    d = runs(folder, "noise_v3")
    d = d[d["lambda"] == 1.0]
    stored = folder / "analysis" / "energy.csv"
    if (folder / "cache" / f"{DATASETS[-1]}_noise1.mat").exists():
        c = {ds: energies(folder / "cache" / f"{ds}_noise1.mat") for ds in DATASETS}
        if folder != RESULTS:
            pd.DataFrame([(ds, v + 1, x) for ds in DATASETS for v, x in enumerate(c[ds])],
                         columns=["dataset", "view", "c"]).to_csv(stored, index=False)
    else:
        c = {ds: g["c"].to_numpy() for ds, g in pd.read_csv(stored).groupby("dataset")}
    alpha = [np.array([float(x) for x in a.split(";")]) for a in d["alpha"]]
    infl = [a / c[ds] for a, ds in zip(alpha, d["dataset"])]
    d = d.assign(alpha_rel=[a[-1] * len(a) for a in alpha], w_rel=[w[-1] / w.sum() * len(w) for w in infl])
    m = d.groupby(["rule", "dataset"])[["alpha_rel", "w_rel", "ACC"]].mean()
    m["lost"] = 100 * (clean[clean["lambda"] == 1.0].groupby(["rule", "dataset"])["ACC"].mean() - m["ACC"])
    m["w_minus_uniform"] = m["w_rel"] - m["w_rel"]["Uniform"].reindex(m.index.get_level_values("dataset")).to_numpy()
    g = m.groupby("rule")
    return pd.DataFrame({"alpha_mean": g["alpha_rel"].mean(), "alpha_max": g["alpha_rel"].max(),
                         "w_mean": g["w_rel"].mean(), "w_max_above_uniform": g["w_minus_uniform"].max(),
                         "ACC": g["ACC"].mean(), "points_lost": g["lost"].mean()})


def with_gejsv(folder: Path, table: pd.DataFrame):
    """The accuracies of a draw with the SVD driver gejsv on the datasets where the driver matters, and the row of
    AGLMFW against AGLMF on CESC (None if the draw has no such runs)."""
    file = folder / "analysis" / "noise_gejsv" / "selection.csv"
    if not file.exists():
        return None, None
    sel, t = pd.read_csv(file).set_index("dataset"), table.copy()
    d = runs(folder, "noise_gejsv")
    for (ds, rule), acc in d[d["lambda"] == 1.0].groupby(["dataset", "rule"])["ACC"].mean().items():
        t.loc[ds, f"{rule} (lambda=1)"] = acc
    t.loc[sel.index, OURS] = sel["ncut_ACC"]
    c = sel.loc["CESC"]
    return t, {"datasets": " ".join(sel.index), "CESC_choice": c["ncut_choice"], "CESC_AGLMFW": c["ncut_ACC"],
               "CESC_AGLMF": c["AGLMF"], "CESC_p": c["vs_AGLMF_p"]}


def main() -> None:
    out = RESULTS / "analysis" / "noise_draws"
    out.mkdir(parents=True, exist_ok=True)
    folders = {STORED: RESULTS} | {int(f.name): f for f in sorted((RESULTS / "noise_draws").glob("[0-9]*"))}
    clean = runs(RESULTS, "v3")
    clean_sel = pd.read_csv(RESULTS / "analysis" / "v3" / "selection.csv").set_index("dataset")
    jobs = {}                                     # select_and_test.py for every draw at the same time
    for draw, folder in folders.items():
        todo = [("noise_gejsv", [f.with_name(f.name.replace("runs", "labels")) for f in folder.glob("runs_noise_gejsv_*.csv")])]
        if draw != STORED:
            todo.append(("noise_v3", [folder / f"labels_noise_v3_{ds}.csv" for ds in DATASETS]))
        for prefix, labels in todo:                                                  # all 650 partitions each?
            if labels and all(f.exists() and sum(1 for _ in f.open()) >= 650 for f in labels):
                jobs[draw, prefix] = subprocess.Popen(
                    [sys.executable, str(HERE / "select_and_test.py"), "--prefix", prefix, "--baseline", "aglmfnoise",
                     "--results", str(folder)], stdout=subprocess.DEVNULL)
    failed = [job for job, process in jobs.items() if process.wait() != 0]
    if failed:
        sys.exit(f"select_and_test.py failed for {failed}")
    draw_rows, set_rows, rule_rows, gejsv_rows, tables, gejsv = [], [], [], [], {}, {}
    first_choice = pd.read_csv(RESULTS / "analysis" / "noise_v3" / "selection.csv").set_index("dataset")["ncut_choice"]
    for draw, folder in folders.items():
        res = folder / "analysis" / "noise_v3"
        if not (res / "selection.csv").exists():
            sys.exit(f"draw {draw} is not complete")
        sel = pd.read_csv(res / "selection.csv").set_index("dataset")
        t = tables[draw] = pd.read_csv(res / "acc_fixed_lambda.csv", index_col="dataset")
        if list(t.index) != sorted(DATASETS) or t.shape[1] != 15 or not (sel["vs_AGLMF_pairs"] == 10).all():
            sys.exit(f"draw {draw} is not complete")
        lost, lost_b = clean_sel["ncut_ACC"] - sel["ncut_ACC"], clean_sel["AGLMF"] - sel["AGLMF"]
        win = (sel["vs_AGLMF_p"] < 0.05) & (sel["vs_AGLMF_diff"] > 0)
        loss = (sel["vs_AGLMF_p"] < 0.05) & (sel["vs_AGLMF_diff"] < 0)
        full = pd.read_csv(res / "summary_with_criteria.csv")
        full["degenerate"] = full["degenerate"].astype(bool)
        covered = pd.Series({ds: pick(g, "ncut")["ACC_mean"] for ds, g in full[full["rule"].isin(COVERED)].groupby("dataset")})
        draw_rows.append({"draw": draw, **tests([t]), "significant_wins": int(win.sum()),
                          "significant_losses": int(loss.sum()),
                          "lost_AGLMFW": 100 * lost.mean(), "lost_AGLMF": 100 * lost_b.mean(),
                          "loses_less": int((lost < lost_b - 1e-9).sum()),
                          "lost_wilcoxon_p": float(stats.wilcoxon((lost_b - lost).round(9),
                                                                  method=stats.PermutationMethod()).pvalue),
                          "choices_changed": int((sel["ncut_choice"] != first_choice.reindex(sel.index)).sum()),
                          "choices_uncovered": int((~sel["ncut_choice"].str.split().str[0].isin(COVERED)).sum()),
                          "covered_only_points": 100 * (covered - sel["ncut_ACC"]).mean()})
        gejsv[draw], cesc = with_gejsv(folder, t)
        if cesc:
            gejsv_rows.append({"draw": draw, **cesc, **tests([gejsv[draw]])})
        for ds, r in sel.iterrows():
            set_rows.append({"draw": draw, "dataset": ds, "choice": r["ncut_choice"], "ACC_AGLMFW": r["ncut_ACC"],
                             "ACC_AGLMF": r["AGLMF"], "points": 100 * r["vs_AGLMF_diff"], "p": r["vs_AGLMF_p"]})
        rule_rows.append(rule_table(folder, clean).assign(draw=draw).reset_index())
    draws, sets, rules = pd.DataFrame(draw_rows), pd.DataFrame(set_rows), pd.concat(rule_rows)
    draws.to_csv(out / "draws.csv", index=False, float_format="%.6g")
    if gejsv_rows:
        pd.DataFrame(gejsv_rows).to_csv(out / "gejsv.csv", index=False, float_format="%.6g")
    sets.to_csv(out / "datasets.csv", index=False, float_format="%.6g")
    rules = rules[["draw"] + [c for c in rules.columns if c != "draw"]]
    rules.to_csv(out / "rules.csv", index=False, float_format="%.6g")

    fmt = lambda x: f"{x:.4g}"
    new = [d for d in folders if d != STORED]
    report = [f"The noise experiment with {len(new)} more draws of the noise view (draw {STORED}: the manuscript)",
              "\nLabel-free AGLMFW against the original AGLMF, nine datasets, 15 entries in the tests",
              draws.T.to_string(header=False, float_format=fmt)]
    groups = ((f"the {len(new)} further draws", new), (f"all {len(folders)} draws", list(folders)))
    lines = lambda r: "\n".join(f"  {k:14s} {v if isinstance(v, (str, bool)) else fmt(v)}" for k, v in r.items())
    for name, group in groups:
        if group:
            report += [f"\nTests on the accuracies averaged over {name}", lines(tests([tables[d] for d in group]))]
    if gejsv_rows:
        report += ["\nWith the SVD driver gejsv in place of gesvd, where an empty cluster leaves the F-update without a unique solution",
                   pd.DataFrame(gejsv_rows).T.to_string(header=False, float_format=fmt)]
        for name, group in groups:
            if group and all(gejsv[d] is not None for d in group):
                report += [f"\nThe same, tests on the accuracies averaged over {name}", lines(tests([gejsv[d] for d in group]))]
    report += ["\nDifference between AGLMFW and AGLMF in points (* p < 0.05, paired over the seeds)",
               sets.assign(x=[f"{a:+.2f}{'*' if p < 0.05 else ''}" for a, p in zip(sets["points"], sets["p"])])
               .pivot(index="dataset", columns="draw", values="x").to_string(),
               "\nConfiguration chosen without labels", sets.pivot(index="dataset", columns="draw", values="choice").to_string()]
    for col, title in (("alpha_mean", "Weight of the noise view / uniform share, mean over the datasets, lambda = 1"),
                       ("alpha_max", "The same, largest over the datasets"),
                       ("w_max_above_uniform", "Influence w of the noise view minus that under uniform weights, largest over the datasets"),
                       ("points_lost", "Accuracy lost to the noise view in points, lambda = 1")):
        t = rules.pivot(index="rule", columns="draw", values=col)
        report += ["\n" + title, t.reindex(MAIN_RULES + sorted(set(t.index) - set(MAIN_RULES))).to_string(float_format=lambda x: f"{x:.3f}")]
    (out / "report.txt").write_text("\n".join(report) + "\n")
    print("\n".join(report) + f"\n\noutputs in {out}")


if __name__ == "__main__":
    main()
