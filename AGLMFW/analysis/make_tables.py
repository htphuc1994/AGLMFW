"""Generate the LaTeX tables and copy the figures of the revised manuscript.

Every number in the tables comes from results_rev1: the raw per-run CSVs (runs_*.csv) and the
outputs of the other analysis scripts (results_rev1/analysis/*), which must be run first:

    python3 analysis/select_and_test.py --prefix v3
    python3 analysis/select_and_test.py --prefix noise_v3 --baseline aglmfnoise
    python3 analysis/noise_and_ablation.py --prefix v3
    python3 analysis/temperature_sensitivity.py
    python3 analysis/convergence.py --prefix v3
    python3 analysis/stability.py                             # needs the labels_*.csv files
    python3 analysis/select_and_test.py --prefix aloi100      # after run_aloi100.sh
    python3 analysis/noise_influence.py                       # the noise view's weight in the update of H
    python3 analysis/observations_figure.py                   # the three observations (Fig. 1); no data
    python3 analysis/spectral_figure.py                       # spectral clustering (Fig. 2); no data
    python3 analysis/overview_figure.py                       # AGLMF and the overview figure (Figs. 3, 4); no data
    python3 analysis/comparison_figure.py                     # AGLMFW against AGLMF (Fig. 5)
    python3 analysis/make_tables.py --out <manuscript>/tables --figures <manuscript>/figures/rev1
    python3 analysis/supplementary_numbers.py                 # numbers quoted in the text

Each table is written as one .tex fragment for \\input in ws-ijitdm.tex.
"""
import argparse
import glob
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paired_test import paired_p  # noqa: E402
from select_and_test import first_rows  # noqa: E402

DATASETS = ["3sources", "BRCA", "CESC", "COIL20", "NGs", "NUS", "ORL", "Scene", "Yale"]
DS_NAME = {"3sources": "3Sources", "BRCA": "BRCA", "CESC": "CESC", "COIL20": "COIL-20", "NGs": "NGs",
           "NUS": "NUS", "ORL": "ORL", "Scene": "Scene", "Yale": "Yale", "ALOI100": "ALOI-100"}
MAIN_RULES = ["Uniform", "InverseResidual", "Entropy", "Quadratic", "Sparsemax", "Entmax15", "Hedge"]
OTHER_RULES = ["Power", "Dirichlet", "Tempered", "EntropyAdam", "UCB", "EntropyAdaptive"]
RULE_NAME = {"Uniform": "Uniform", "InverseResidual": "Inverse residual (AGLMF)",
             "Entropy": "Entropy (soft-min)", "Quadratic": "Squared $\\ell_2$ (quadratic)",
             "Sparsemax": "Sparsemax ($\\ell_2$, $\\gamma=1/2$)", "Entmax15": "Tsallis-1.5 (entmax)",
             "Hedge": "Hedge (online)", "Power": "Power", "Dirichlet": "Dirichlet offset",
             "Tempered": "Tempered inverse loss", "EntropyAdam": "Entropy-EMA", "UCB": "UCB",
             "EntropyAdaptive": "Entropy-targeted"}   # EntropyAdam keeps only an EMA of the soft-min weights
UP, DOWN = "\\textsuperscript{$\\blacktriangle$}", "\\textsuperscript{$\\triangledown$}"
SHORT = {"Uniform": "Uniform", "InverseResidual": "Inv. residual", "Entropy": "Entropy", "Quadratic": "Quadratic",
         "Sparsemax": "Sparsemax", "Entmax15": "Tsallis-1.5", "Hedge": "Hedge", "Power": "Power",
         "Dirichlet": "Dirichlet", "Tempered": "Tempered", "EntropyAdam": "Entropy-EMA", "UCB": "UCB",
         "EntropyAdaptive": "Entropy-targeted"}


def num(x, d=1) -> str:
    """A number with a typographic minus sign."""
    s = f"{x:.{d}f}"
    return "$-$" + s[1:] if s.startswith("-") else s


def runs(results: Path, pattern: str) -> pd.DataFrame:
    files = sorted(glob.glob(str(results / pattern)))
    frames = [f for f in (pd.read_csv(x) for x in files) if not f.empty]
    if not frames:
        return pd.DataFrame()
    return first_rows(pd.concat(frames, ignore_index=True), pattern)


def f3(x) -> str:
    return "--" if pd.isna(x) else f"{x:.3f}"


def stk(m, s, marker: str = "") -> str:
    """A mean with its standard deviation stacked below it in one cell (\\stk is defined in the manuscript).
    A significance marker sits in a zero-width box, so it does not shift the number."""
    if pd.isna(m):
        return "--"
    return f"\\stk{{{m:.3f}" + (f"\\rlap{{{marker}}}" if marker else "") + f"}}{{{s:.3f}}}"


def tabular(colspec: str, rows: list, sep: str = "3pt") -> str:
    """A booktabs tabular as wide as the text, so that every table and its caption span the page: sep is
    the smallest gap between columns, and the spare width is spread evenly between them
    (\\extracolsep{\\fill}); no outer padding (@{} at both ends). Rows are the lines between the rules."""
    return "\n".join([f"\\setlength{{\\tabcolsep}}{{{sep}}}%",
                      f"\\begin{{tabular*}}{{\\textwidth}}{{@{{\\extracolsep{{\\fill}}}}{colspec}@{{}}}}", "\\toprule",
                      *rows, "\\bottomrule", "\\end{tabular*}"])


def tbl(caption: str, label: str, content: str) -> str:
    """A table in the journal's style: the class's \\tbl sets the caption above the table, both in 8 pt, with
    the caption as wide as the table. No scaling, so every table has the same type size."""
    return "\n".join(["\\begin{table}[t]", f"\\tbl{{{caption}\\label{{{label}}}}}", f"{{{content}}}",
                      "\\end{table}"])


def mark(diff, p) -> str:
    if pd.isna(p) or p >= 0.05:
        return ""
    return UP if diff > 0 else DOWN


def noise_share(alpha: str) -> float:
    w = np.array([float(x) for x in str(alpha).split(";")])
    return w[-1] * len(w)


def write(out: Path, name: str, body: str) -> None:
    (out / name).write_text("% Generated by analysis/make_tables.py from results_rev1; do not edit by hand.\n"
                            + body + "\n")
    print("wrote", out / name)


def table_main(A: Path, out: Path) -> None:
    """ACC of AGLMF and of AGLMFW configured by Ncut, clean and with the noise view."""
    rows = []
    for prefix in ["v3", "noise_v3"]:
        sel = pd.read_csv(A / prefix / "selection.csv").set_index("dataset")
        summ = pd.read_csv(A / prefix / "summary_with_criteria.csv")
        for ds in DATASETS:
            r = sel.loc[ds]
            rule, lam = r["ncut_choice"].split(" lam=")
            s = summ[(summ.dataset == ds) & (summ.rule == rule) & (summ["lambda"] == float(lam))].iloc[0]
            rows.append(dict(prefix=prefix, ds=ds, ag=r["AGLMF"], ag_sd=r["AGLMF_SD"], w=s["ACC_mean"],
                             w_sd=s["ACC_std"], diff=r["vs_AGLMF_diff"], p=r["vs_AGLMF_p"],
                             choice=f"{SHORT[rule]}, {float(lam):g}", oracle=r["oracle_ACC"]))
    t = pd.DataFrame(rows)
    c, n = t[t.prefix == "v3"].set_index("ds"), t[t.prefix == "noise_v3"].set_index("ds")
    caption = ("ACC of the original AGLMF and of AGLMFW configured without labels (the weighting rule "
               "and $\\lambda$ chosen by Ncut), on clean data and with an appended pure-noise view: "
               "mean over ten seeds, with the standard deviation below it. Configuration: the rule and $\\lambda$ "
               "chosen; with the noise view the choice is made again, on the data that include it. "
               f"{UP} and {DOWN}: AGLMFW significantly more or less accurate than AGLMF (paired two-sided "
               "Wilcoxon test over the seeds, $p<0.05$, not adjusted for multiple comparisons). Oracle: the best "
               "mean ACC in hindsight, an upper bound that uses the labels. "
               f"Wins/ties/losses: datasets with {UP}, without a marker and with {DOWN}.")
    rows = [" & \\multicolumn{4}{c}{Clean data} & \\multicolumn{3}{c}{With the noise view} \\\\",
            "\\cmidrule(lr){2-5}\\cmidrule(lr){6-8}",
            "Dataset & AGLMF & AGLMFW & Configuration & Oracle & AGLMF & AGLMFW & Configuration \\\\", "\\midrule"]
    for ds in DATASETS:
        a, b = c.loc[ds], n.loc[ds]
        rows.append(f"{DS_NAME[ds]} & {stk(a.ag, a.ag_sd)} & {stk(a.w, a.w_sd, mark(a['diff'], a.p))} & "
                    f"{a.choice} & {f3(a.oracle)} & {stk(b.ag, b.ag_sd)} & "
                    f"{stk(b.w, b.w_sd, mark(b['diff'], b.p))} & {b.choice} \\\\")
    wl = lambda d: (f"{int(((d['diff'] > 0) & (d.p < 0.05)).sum())}/{int((d.p >= 0.05).sum())}/"
                    f"{int(((d['diff'] < 0) & (d.p < 0.05)).sum())}")
    rows += ["\\midrule",
             f"Mean & {f3(c.ag.mean())} & {f3(c.w.mean())} & & {f3(c.oracle.mean())} & {f3(n.ag.mean())} & "
             f"{f3(n.w.mean())} & \\\\",
             f"Wins/ties/losses & & {wl(c)} & & & & {wl(n)} & \\\\"]
    write(out, "tab_main.tex", tbl(caption, "tab:main", tabular("lcclcccl", rows, "2pt")))


def table_metrics(R: Path, A: Path, out: Path) -> None:
    """Six metrics, mean (SD), AGLMF and the Ncut-selected AGLMFW, clean data; then the stability
    measures of analysis/stability.py."""
    sel = pd.read_csv(A / "v3" / "selection.csv").set_index("dataset")
    stab = pd.read_csv(A / "stability" / "stability.csv").set_index(["dataset", "method"])
    w = runs(R, "runs_v3_*.csv")
    ag = runs(R, "runs_aglmf_*.csv")
    mets = [("ACC", "ACC"), ("NMI", "NMI"), ("Purity", "Purity"), ("Fscore", "F-score"),
            ("Precision", "Precision"), ("ARI", "ARI")]
    caption = ("Six clustering metrics on clean data (mean over ten seeds, with the standard deviation below it) "
               "and three label-free measures, for the original AGLMF and AGLMFW configured without labels "
               "(Table~\\ref{tab:main}). Seeds: mean NMI between the partitions of different seeds. Noise: mean "
               "NMI between the partitions without and with the appended noise view, same configuration and seed. "
               "Views: effective number of views, $\\exp(-\\sum_v\\alpha^{(v)}\\log\\alpha^{(v)})$, out of $n_v$ "
               "(the AGLMF code does not report its weights). Table~\\ref{tab:clust_metrics} defines each measure.")
    rows = [f" & & \\multicolumn{{{len(mets)}}}{{c}}{{Agreement with the classes}} & "
            "\\multicolumn{3}{c}{Without labels} \\\\",
            f"\\cmidrule(lr){{3-{2 + len(mets)}}}\\cmidrule(lr){{{3 + len(mets)}-{5 + len(mets)}}}",
            "Dataset & Method & " + " & ".join(m for _, m in mets) + " & Seeds & Noise & Views \\\\",
            "\\midrule"]
    for ds in DATASETS:
        rule, lam = sel.loc[ds, "ncut_choice"].split(" lam=")
        mine = w[(w.dataset == ds) & (w.rule == rule) & (w["lambda"] == float(lam))]
        base = ag[ag.dataset == ds].drop_duplicates(subset=["seed"])
        for label, d in [("AGLMF", base), ("AGLMFW", mine)]:
            cells = [stk(d[c].mean(), d[c].std()) for c, _ in mets]
            s = stab.loc[(ds, label)]
            views = "--" if pd.isna(s.effective_views) else f"{s.effective_views:.2f}/{int(s.n_views)}"
            cells += [f3(s.seed_stability), f3(s.noise_stability), views]
            first = DS_NAME[ds] if label == "AGLMF" else ""
            rows.append(f"{first} & {label} & " + " & ".join(cells) + " \\\\")
        if ds != DATASETS[-1]:
            rows.append("\\addlinespace[2pt]")
    write(out, "tab_metrics.tex", tbl(caption, "tab:metrics", tabular("ll" + "c" * len(mets) + "ccc", rows, "2.75pt")))


def table_rules(A: Path, out: Path, rules, name, label, caption) -> None:
    """Mean ACC of each rule at lambda = 1 (the graph update is essentially idle there), clean data."""
    s = pd.read_csv(A / "v3" / "summary_with_criteria.csv")
    s = s[s["lambda"] == 1.0]
    rows = ["Rule & " + " & ".join(DS_NAME[d] for d in DATASETS) + " & Mean \\\\", "\\midrule"]
    for r in rules:
        g = s[s.rule == r].set_index("dataset")["ACC_mean"].reindex(DATASETS)
        rows.append(f"{SHORT[r]} & " + " & ".join(f3(x) for x in g) + f" & {f3(g.mean())} \\\\")
    write(out, name, tbl(caption, label, tabular("l" + "r" * (len(DATASETS) + 1), rows)))


def table_ablation(R: Path, A: Path, out: Path) -> None:
    """Graph update on vs off: significant changes per lambda, and the Ncut-chosen lambda."""
    on = runs(R, "runs_v3_*.csv")
    off = runs(R, "runs_abl_v3_*.csv")
    rules = MAIN_RULES + OTHER_RULES
    counts = []
    for lam in [1, 3, 10, 30, 100]:
        better = worse = cells = 0
        for r in rules:
            for ds in DATASETS:
                a = on[(on.dataset == ds) & (on.rule == r) & (on["lambda"] == lam)][["seed", "ACC"]]
                b = off[(off.dataset == ds) & (off.rule == r)][["seed", "ACC"]]
                m = a.merge(b, on="seed", suffixes=("", "_off"))
                if len(m) < 2:
                    continue
                cells += 1
                p = paired_p(m.ACC, m.ACC_off, ds)
                d = (m.ACC - m.ACC_off).mean()
                better += int(p < 0.05 and d > 0)
                worse += int(p < 0.05 and d < 0)
        counts.append((lam, better, worse, cells))
    t = pd.read_csv(A / "ablation_v3" / "ablation_table.csv", index_col=0)
    caption = ("Ablation of the graph update on clean data. Top: rule-and-dataset results (13 rules $\\times$ 9 datasets) "
               "that the update changes significantly at each $\\lambda$ (paired two-sided Wilcoxon test over ten seeds, "
               "$p<0.05$, not adjusted for multiple comparisons, so the counts are descriptive). With the update "
               "off, $\\lambda$ cancels (Section~\\ref{subsec:ablation}), so one set of runs serves every "
               "$\\lambda$. Bottom: mean ACC (ten seeds) of the original AGLMF (Table~\\ref{tab:main}), for reference, and of "
               "three rules with the update switched off (off) and switched on with $\\lambda$ chosen by Ncut (on).")
    top = ["$\\lambda$ & " + " & ".join(str(c[0]) for c in counts) + " \\\\", "\\midrule",
           "Better with the update & " + " & ".join(str(c[1]) for c in counts) + " \\\\",
           "Worse with the update & " + " & ".join(str(c[2]) for c in counts) + " \\\\",
           "Results compared & " + " & ".join(str(c[3]) for c in counts) + " \\\\"]
    bottom = ["Configuration & " + " & ".join(DS_NAME[d] for d in DATASETS) + " & Mean \\\\", "\\midrule"]
    for idx in t.index:
        if "Ncut lambda" in idx and not idx.endswith("(Ncut lambda)"):
            continue                                   # the rows that list the chosen lambda values
        label = (idx.replace("AGLMF original", "AGLMF (original)").replace(", update on (Ncut lambda)", ", on")
                 .replace(", update off", ", off").replace("InverseResidual", "Inv. residual")
                 .replace("Entmax15", "Tsallis-1.5"))
        bottom.append(f"{label} & " + " & ".join(f3(t.loc[idx, d]) for d in DATASETS)
                      + f" & {f3(t.loc[idx, 'mean'])} \\\\")
    # both panels in one box, so the class's \tbl sets them, and the caption, in the same 8 pt
    content = "\n".join(["\\begin{tabular}{@{}c@{}}", tabular("lrrrrr", top), "\\\\ \\noalign{\\vskip 8pt}",
                         tabular("l" + "r" * (len(DATASETS) + 1), bottom), "\\end{tabular}"])
    write(out, "tab_ablation.tex", tbl(caption, "tab:ablation", content))


def table_noise(R: Path, out: Path) -> None:
    """Noise-view weight share and ACC lost, lambda = 1, three model versions, from the raw runs; and, for the
    corrected model, the noise view's weight in the update of H (analysis/noise_influence.py)."""
    versions = [("Symmetric target", "runs_grid_*.csv", "runs_noise_sym_*.csv"),
                ("Row-normalised target", "runs_rn_*.csv", "runs_noise_rn_*.csv"),
                ("Corrected model", "runs_v3_*.csv", "runs_noise_v3_*.csv")]
    share, lost = {}, {}
    for name, clean_pat, noise_pat in versions:
        cl = runs(R, clean_pat); no = runs(R, noise_pat)
        cl, no = cl[cl["lambda"] == 1], no[no["lambda"] == 1]
        no = no.assign(share=no["alpha"].map(noise_share))
        for r in MAIN_RULES + OTHER_RULES:
            s_ds, l_ds = [], []
            for ds in DATASETS:
                a = cl[(cl.dataset == ds) & (cl.rule == r)]["ACC"]
                b = no[(no.dataset == ds) & (no.rule == r)]
                if len(a) and len(b):
                    s_ds.append(b["share"].mean())
                    l_ds.append(100 * (a.mean() - b["ACC"].mean()))
            share[(name, r)] = np.mean(s_ds) if s_ds else np.nan
            lost[(name, r)] = np.mean(l_ds) if l_ds else np.nan
    names = [v[0] for v in versions]
    infl = pd.read_csv(R / "analysis" / "noise_influence" / "runs.csv")
    infl = infl[infl["lambda"] == 1]
    w_share = infl.groupby(["rule", "dataset"])["w_share"].mean().groupby("rule").mean()
    caption = ("A 100-dimensional pure-noise view appended to every dataset ($\\lambda=1$, mean over the nine "
               "datasets and ten seeds). Left: the noise view's weight $\\alpha$ as a multiple of its uniform share "
               "(1 = equal weights), and, for the corrected model, its weight $w$ in the update of $H$, "
               "$w_v\\propto\\alpha^{(v)}/c_v$ (in the other two models $w=\\alpha$). Right: accuracy lost to the "
               "noise view, in points. Symm.: the loss of AGLMF transcribed directly (symmetric target); Row-norm.: the "
               "row-normalised target, correction (a) only; Corrected: corrections (a) to (c) of "
               "Section~\\ref{subsec:variational}. Below the line: the further rules of \\ref{app:rules}. The power rule gives "
               "the worst view zero weight, a real view on clean data, so the noise view, which takes that zero "
               "weight instead, raises its mean accuracy (negative loss).")
    rows = [" & \\multicolumn{4}{c}{Noise-view weight / uniform share} & \\multicolumn{3}{c}{ACC lost (points)} \\\\",
            "\\cmidrule(lr){2-5}\\cmidrule(lr){6-8}",
            " & \\multicolumn{3}{c}{$\\alpha$} & \\multicolumn{1}{c}{$w$} & & & \\\\",
            "\\cmidrule(lr){2-4}\\cmidrule(lr){5-5}",
            "Rule & Symm. & Row-norm. & Corrected & Corrected & Symm. & Row-norm. & Corrected \\\\", "\\midrule"]
    for r in MAIN_RULES + OTHER_RULES:
        if r == OTHER_RULES[0]:
            rows.append("\\midrule")
        rows.append(f"{SHORT[r]} & " + " & ".join(f"{share[(n, r)]:.2f}" for n in names)
                    + f" & {w_share.get(r, np.nan):.2f} & " + " & ".join(num(lost[(n, r)]) for n in names) + " \\\\")
    write(out, "tab_noise.tex", tbl(caption, "tab:noise", tabular("lrrrrrrr", rows, "1.8pt")))


def table_temperature(A: Path, out: Path) -> None:
    """The values of the temperature figure: mean ACC over the nine datasets, lambda = 1, clean and with the noise view."""
    temps = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0]
    fam = [("Entropy", "Entropy ($\\tau$)"), ("Quadratic", "Squared $\\ell_2$ ($\\gamma$)"),
           ("Entmax15", "Tsallis-1.5 ($\\tau$)"), ("Hedge", "Hedge ($\\eta$)")]
    parts = [pd.read_csv(A / "temperature_v3" / f) for f in ("acc_clean.csv", "acc_noise.csv")]
    n = len(temps)
    rows = [f" & \\multicolumn{{{n}}}{{c}}{{Clean data}} & \\multicolumn{{{n}}}{{c}}{{With the noise view}} \\\\",
            f"\\cmidrule(lr){{2-{n + 1}}}\\cmidrule(lr){{{n + 2}-{2 * n + 1}}}",
            "Rule (parameter)" + 2 * "".join(f" & {t:g}" for t in temps) + " \\\\", "\\midrule"]
    for r, label in fam:
        g = [d[d.rule == r].set_index("temp")["mean"] for d in parts]
        rows.append(label + "".join(f" & {f3(x.get(t, np.nan))}" for x in g for t in temps) + " \\\\")
    uni = [f3(d[d.rule == "Uniform"]["mean"].iloc[0]) for d in parts]
    # the two defaults that are not on the grid (temperature_sensitivity.py adds them from the main runs)
    off = [[f3(d[(d.rule == r) & np.isclose(d["temp"], t)]["mean"].iloc[0]) for r, t in (("Quadratic", 0.05), ("Hedge", 0.5))]
           for d in parts]
    caption = ("The values of Figure~\\ref{fig:temperature}: mean ACC over the nine datasets and ten seeds, by rule family and "
               "temperature ($\\lambda=1$). For Hedge the parameter is a learning rate, so larger values give sharper "
               f"weights. Uniform weights: {uni[0]} on clean data and {uni[1]} with the noise view. The defaults $\\gamma=0.05$ and "
               f"$\\eta=0.5$ lie between the columns: {off[0][0]} and {off[0][1]} on clean data, {off[1][0]} and {off[1][1]} "
               "with the noise view.")
    half = n * "r"
    write(out, "tab_temperature.tex",
          tbl(caption, "tab:temperature", tabular("l" + half + "@{\\hspace{12pt}\\extracolsep{\\fill}}" + half, rows, "1.5pt")))


def table_aloi(R: Path, A: Path, out: Path) -> None:
    """ALOI-100: mean (SD) ACC and NMI by rule and lambda, and the Ncut-chosen configuration."""
    d = runs(R, "runs_aloi100_*.csv")
    d = d[d.dataset == "ALOI100"]
    if d.empty or d.groupby(["rule", "lambda"]).size().min() < 10:
        print("ALOI-100 runs incomplete; tab_aloi.tex not written")
        return
    sel = A / "aloi100" / "selection.csv"
    chosen = pd.read_csv(sel).iloc[0]["ncut_choice"] if sel.exists() else ""
    if chosen:
        r_, l_ = chosen.split(" lam=")
        chosen = f"{SHORT[r_].replace('. ', '.' + chr(92) + ' ')}, $\\lambda={float(l_):g}$"
    lams = sorted(d["lambda"].unique())
    caption = ("ALOI-100 (10,800 samples, four views, 100 clusters): ACC and NMI by rule and $\\lambda$, mean "
               f"over ten seeds with the standard deviation below it. Configuration chosen by Ncut: "
               f"{chosen}. Median wall-clock time per run, with seven runs in parallel: {d['time_s'].median():.0f} s.")
    rows = [" & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{$\\lambda={l:g}$}}" for l in lams) + " \\\\",
            "".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(lams))),
            "Rule & " + " & ".join(["ACC & NMI"] * len(lams)) + " \\\\", "\\midrule"]
    for r in MAIN_RULES:
        cells = []
        for l in lams:
            g = d[(d.rule == r) & (d["lambda"] == l)]
            cells += [stk(g.ACC.mean(), g.ACC.std()), stk(g.NMI.mean(), g.NMI.std())]
        rows.append(f"{SHORT[r]} & " + " & ".join(cells) + " \\\\")
    write(out, "tab_aloi.tex", tbl(caption, "tab:aloi", tabular("l" + "cc" * len(lams), rows)))


def table_ranks(A: Path, out: Path) -> None:
    """Friedman average ranks of the 15 methods (13 rules at lambda = 1, label-free AGLMFW, AGLMF), clean
    and with the noise view, with Holm's post-hoc test against the label-free AGLMFW. Uses the same input
    tables and the same Friedman function as select_and_test.py."""
    import math
    import sys
    from scipy import stats
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from select_and_test import friedman_nemenyi
    control = "AGLMFW (ncut-selected)"
    res = {}
    for part, prefix in [("clean", "v3"), ("noise", "noise_v3")]:
        t = pd.read_csv(A / prefix / "acc_fixed_lambda.csv", index_col=0).dropna(axis=1)
        chi2, p, cd, avg = friedman_nemenyi(t)
        n_data, k = t.shape
        se = math.sqrt(k * (k + 1) / (6.0 * n_data))
        others = [c for c in t.columns if c != control]
        pval = {c: float(2 * stats.norm.sf(abs(avg[c] - avg[control]) / se)) for c in others}
        sig, rejecting = {}, True
        for i, c in enumerate(sorted(others, key=lambda c: pval[c])):
            rejecting = rejecting and pval[c] <= 0.05 / (len(others) - i)
            sig[c] = rejecting
        res[part] = dict(chi2=chi2, p=p, cd=cd, avg=avg, sig=sig, n=n_data, k=k)

    def name(col):
        if col == control:
            return "AGLMFW (label-free)"
        if col == "AGLMF (original)":
            return "AGLMF (original)"
        return RULE_NAME[col.replace(" (lambda=1)", "")] + ", $\\lambda=1$"

    order = list(res["clean"]["avg"].sort_values().index)
    pf = lambda p: f"={p:.2g}" if p >= 0.001 else "<0.001"
    c, n = res["clean"], res["noise"]
    caption = ("Average ranks of the Friedman test on mean ACC over the nine datasets (1 = best; from the unrounded "
               "means, equal means sharing the average rank): the 13 rules at "
               "$\\lambda=1$, AGLMFW configured without labels and the original AGLMF. "
               f"Clean data: $\\chi^2={c['chi2']:.1f}$, $p{pf(c['p'])}$; with the noise view: "
               f"$\\chi^2={n['chi2']:.1f}$, $p{pf(n['p'])}$; Nemenyi critical difference {c['cd']:.2f}. "
               "$^{*}$: significantly worse than the label-free AGLMFW after Holm's correction at the 0.05 level.")
    rows = ["Method & Clean data & With the noise view \\\\", "\\midrule"]
    for col in order:
        cell = lambda part: (f"{res[part]['avg'][col]:.2f}" + ("$^{*}$" if res[part]['sig'].get(col) else "\\phantom{$^{*}$}"))
        rows.append(f"{name(col)} & {cell('clean')} & {cell('noise')} \\\\")
    write(out, "tab_ranks.tex", tbl(caption, "tab:ranks", tabular("lrr", rows, "4pt")))


BASE = ["CoTraining", "CoReg", "AMGL", "AASC", "MVGL", "AWP", "LMVSC", "GMC", "MFLVC"]
DETERMINISTIC = {"GMC", "MVGL", "LMVSC"}   # no randomness (LMVSC fixes its own seed)
BASE_NAME = {"CoTraining": "Co-training", "CoReg": "Co-reg.", "AMGL": "AMGL", "AASC": "AASC",
             "MVGL": "MVGL", "AWP": "AWP", "LMVSC": "LMVSC", "GMC": "GMC", "MFLVC": "MFLVC",
             "AGLMF": "AGLMF", "AGLMFW": "AGLMFW"}


def method_runs(R: Path, A: Path) -> dict:
    """{method: {dataset: DataFrame indexed by seed 1..10 with ACC and NMI}}. AGLMFW is the configuration
    chosen without labels; a deterministic method's single run stands for every seed."""
    out = {}
    sel = pd.read_csv(A / "v3" / "selection.csv").set_index("dataset")
    w = runs(R, "runs_v3_*.csv")
    out["AGLMFW"] = {}
    for ds in DATASETS:
        rule, lam = sel.loc[ds, "ncut_choice"].split(" lam=")
        g = w[(w.dataset == ds) & (w.rule == rule) & (w["lambda"] == float(lam))]
        out["AGLMFW"][ds] = g.drop_duplicates(subset=["seed"]).set_index("seed")[["ACC", "NMI"]].sort_index()
    sources = {"AGLMF": runs(R, "runs_aglmf_*.csv")}
    for b in BASE:
        sources[b] = runs(R, f"runs_base_{b}*.csv")
    for m, d in sources.items():
        if d.empty:
            continue
        out[m] = {}
        for ds in DATASETS:
            g = d[d.dataset == ds].drop_duplicates(subset=["seed"]).set_index("seed")[["ACC", "NMI"]].sort_index()
            if m in DETERMINISTIC and len(g) == 1:          # deterministic: one run for every seed
                g = pd.concat([g] * 10, ignore_index=True)
                g.index = range(1, 11)
            if len(g) == 10:                                 # a stochastic method needs all 10 seeds
                out[m][ds] = g
    return out


def table_baselines(R: Path, A: Path, out: Path) -> None:
    import math
    import sys
    from scipy import stats
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from select_and_test import friedman_nemenyi
    M = method_runs(R, A)
    methods = [m for m in ["AGLMF"] + BASE + ["AGLMFW"] if m in M and len(M[m]) == len(DATASETS)]
    missing = [m for m in ["AGLMF"] + BASE if m not in methods]
    acc = pd.DataFrame({m: {ds: M[m][ds]["ACC"].mean() for ds in DATASETS} for m in methods})
    chi2, p, cd, avg = friedman_nemenyi(acc)
    n_data, k = acc.shape
    se = math.sqrt(k * (k + 1) / (6.0 * n_data))
    others = [c for c in methods if c != "AGLMFW"]
    pval = {c: float(2 * stats.norm.sf(abs(avg[c] - avg["AGLMFW"]) / se)) for c in others}
    holm, rejecting = {}, True
    for i, c in enumerate(sorted(others, key=lambda c: pval[c])):
        rejecting = rejecting and pval[c] <= 0.05 / (len(others) - i)
        holm[c] = rejecting
    caption = ("Mean ACC over ten seeds on clean data of the compared methods, each with the setting fixed in advance in "
               "Sections~\\ref{subsec:baselines} and~\\ref{subsec:protocol}, and of AGLMFW configured without labels. "
               "Co-reg.: co-regularised clustering. "
               f"{UP}/{DOWN}: significantly more/less accurate than AGLMFW (paired two-sided Wilcoxon test over the seeds, "
               "$p<0.05$, not adjusted for multiple comparisons); the best result per dataset is in bold. Last column: average rank of the Friedman test "
               f"($\\chi^2={chi2:.1f}$, $p" + (f"={p:.2g}" if p >= 0.001 else "<0.001") + f"$, Nemenyi critical "
               f"difference {cd:.2f}); $^{{*}}$: significantly worse than AGLMFW after Holm's correction. Standard "
               "deviations and NMI are given in Table~\\ref{tab:baselines_sd}."
               + (f" \\pending{{not yet run: {', '.join(missing)}}}" if missing else ""))
    lines = ["Method & " + " & ".join(DS_NAME[d] for d in DATASETS) + " & Rank \\\\", "\\midrule"]
    best = acc.max(axis=1)
    for m in methods:
        cells = []
        for ds in DATASETS:
            v = acc.loc[ds, m]
            s = f3(v)
            if m != "AGLMFW":
                a, b = M["AGLMFW"][ds]["ACC"], M[m][ds]["ACC"]
                pr = pd.concat([a, b], axis=1, keys=["a", "b"]).dropna()
                pv = paired_p(pr["b"], pr["a"], ds)
                mk = mark(v - acc.loc[ds, "AGLMFW"], pv)
                s += f"\\rlap{{{mk}}}" if mk else ""      # zero width, so the numbers stay aligned
            if abs(v - best[ds]) < 1e-12:
                s = "\\textbf{" + s + "}"
            cells.append(s)
        rank = f"{avg[m]:.2f}" + ("$^{*}$" if holm.get(m) else "\\phantom{$^{*}$}")
        if m == "AGLMFW":
            lines.append("\\midrule")
        lines.append(f"{BASE_NAME[m]} & " + " & ".join(cells) + f" & {rank} \\\\")
    write(out, "tab_baselines.tex",
          tbl(caption, "tab:baselines", tabular("l" + "r" * len(DATASETS) + "r", lines, "2.5pt")))
    # appendix: ACC and NMI with their standard deviations
    caption = ("ACC and NMI of the compared methods on clean data: mean over ten seeds, with the standard "
               "deviation below it. Co-reg.: co-regularised clustering. "
               "GMC and MVGL are deterministic and LMVSC fixes its seed, so their standard deviation is zero.")
    lines = ["Method & Metric & " + " & ".join(DS_NAME[d] for d in DATASETS) + " \\\\", "\\midrule"]
    for m in methods:
        for met in ["ACC", "NMI"]:
            cells = [stk(M[m][ds][met].mean(), M[m][ds][met].std()) for ds in DATASETS]
            first = BASE_NAME[m] if met == "ACC" else ""
            lines.append(f"{first} & {met} & " + " & ".join(cells) + " \\\\")
        if m != methods[-1]:
            lines.append("\\addlinespace[2pt]")
    write(out, "tab_baselines_sd.tex",
          tbl(caption, "tab:baselines_sd", tabular("ll" + "c" * len(DATASETS), lines, "2.25pt")))


def copy_figures(A: Path, figs: Path) -> None:
    figs.mkdir(parents=True, exist_ok=True)
    # only the files the manuscript includes (Figs. 1-9; Figs. 1 to 5 are drawn by observations_figure.py,
    # spectral_figure.py, overview_figure.py and comparison_figure.py). Figs. 1 and 5 to 9 come as one
    # file per panel, set side by side in the manuscript with LaTeX sub-captions.
    panels = ([(f"observations/observations_{c}.pdf", f"observations_{c}.pdf") for c in "abc"]
              + [(f"comparison/accuracy_difference_{c}.pdf", f"accuracy_difference_{c}.pdf") for c in "ab"]
              + [(f"temperature_v3/accuracy_vs_{x}_{c}.pdf", f"accuracy_vs_{x}_{c}.pdf")
                 for x in ("temperature", "sharpness") for c in "ab"]
              + [(f"convergence_v3/objective_traces_{c}.pdf", f"objective_traces_{c}.pdf") for c in "abcd"]
              + [(f"convergence_v3/weight_trajectories_noise_{c}.pdf", f"weight_trajectories_noise_{c}.pdf")
                 for c in ("a", "b", "c", "legend")])
    for src, dst in panels + [("spectral/spectral_pipeline.pdf", "spectral_pipeline.pdf"),
                              ("overview/aglmf_overview.pdf", "aglmf_overview.pdf"),
                              ("overview/overview.pdf", "overview.pdf")]:
        if (A / src).exists():
            shutil.copyfile(A / src, figs / dst)
            print("copied", figs / dst)


def selected_runs(R: Path, A: Path, prefix: str) -> dict:
    """Per-seed ACC of AGLMFW configured by the normalised cut, per dataset (prefix v3 or noise_v3)."""
    sel = pd.read_csv(A / prefix / "selection.csv").set_index("dataset")
    w = runs(R, f"runs_{prefix}_*.csv")
    out = {}
    for ds in DATASETS:
        rule, lam = sel.loc[ds, "ncut_choice"].split(" lam=")
        d = w[(w.dataset == ds) & (w.rule == rule) & (w["lambda"] == float(lam))]
        out[ds] = d.drop_duplicates(subset=["seed"]).set_index("seed")["ACC"].sort_index()
    return out


def main_table_means(A: Path, prefix: str) -> dict:
    """The means of AGLMF and of the label-free AGLMFW exactly as tab_main.tex shows them (same
    source), so that a mean that falls on a rounding tie is printed alike in both tables."""
    sel = pd.read_csv(A / prefix / "selection.csv").set_index("dataset")
    summ = pd.read_csv(A / prefix / "summary_with_criteria.csv")
    out = {}
    for ds in DATASETS:
        rule, lam = sel.loc[ds, "ncut_choice"].split(" lam=")
        s = summ[(summ.dataset == ds) & (summ.rule == rule) & (summ["lambda"] == float(lam))].iloc[0]
        out[ds] = (sel.loc[ds, "AGLMF"], s["ACC_mean"])
    return out


def table_aglmf_eq(R: Path, A: Path, out: Path) -> None:
    """AGLMF as released, AGLMF-eq (the released code brought into line with the equations of its paper,
    AGLMF_eq.m) and AGLMFW configured without labels, clean and with the noise view. The means of AGLMF
    and AGLMFW are those of tab_main.tex; the tests use the per-seed results."""
    per = lambda d, ds: d[d.dataset == ds].drop_duplicates(subset=["seed"]).set_index("seed")["ACC"].sort_index()
    parts = {"clean": (runs(R, "runs_aglmfeq_*.csv"), selected_runs(R, A, "v3"), main_table_means(A, "v3")),
             "noise": (runs(R, "runs_aglmfeqnoise_*.csv"), selected_runs(R, A, "noise_v3"),
                       main_table_means(A, "noise_v3"))}
    t = {}
    for part, (eq, w, shown) in parts.items():
        for ds in DATASETS:
            e, x = per(eq, ds), w[ds]
            common = e.index.intersection(x.index)
            t[(part, ds)] = dict(a=shown[ds][0], e=e.mean(), w=shown[ds][1],
                                 m=mark(x.loc[common].mean() - e.loc[common].mean(),
                                        paired_p(x.loc[common], e.loc[common], ds)),
                                 n=len(e))
    caption = ("ACC of AGLMF as released (as in Table~\\ref{tab:main}), of AGLMF-eq, the same code "
               "brought into line with the equations of the AGLMF paper (\\ref{app:baselines}), and of AGLMFW "
               "configured without labels. Top: mean over ten seeds on clean data and with the appended noise view. "
               f"{UP} and {DOWN}: AGLMFW significantly more or less accurate than AGLMF-eq (paired two-sided "
               "Wilcoxon test over the seeds, $p<0.05$, not adjusted for multiple comparisons). Bottom: accuracy "
               "lost to the noise view, in points.")
    top = [" & \\multicolumn{3}{c}{Clean data} & \\multicolumn{3}{c}{With the noise view} \\\\",
           "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
           "Dataset & AGLMF & AGLMF-eq & AGLMFW & AGLMF & AGLMF-eq & AGLMFW \\\\",
           "\\midrule"]
    for ds in DATASETS:
        c, n = t[("clean", ds)], t[("noise", ds)]
        top.append(f"{DS_NAME[ds]} & {f3(c['a'])} & {f3(c['e'])} & {f3(c['w'])}\\rlap{{{c['m']}}} & "
                   f"{f3(n['a'])} & {f3(n['e'])} & {f3(n['w'])}\\rlap{{{n['m']}}} \\\\")
    mean = {(p, k): np.mean([t[(p, ds)][k] for ds in DATASETS]) for p in parts for k in "aew"}
    top += ["\\midrule", "Mean & " + " & ".join(f3(mean[(p, k)]) for p in parts for k in "aew") + " \\\\"]
    # the drops, with the datasets across, as in the bottom panel of tab_ablation.tex
    bottom = ["ACC lost (points) & " + " & ".join(DS_NAME[d] for d in DATASETS) + " & Mean \\\\", "\\midrule"]
    for k, name in zip("aew", ["AGLMF", "AGLMF-eq", "AGLMFW"]):
        bottom.append(f"{name} & " + " & ".join(num(100 * (t[('clean', ds)][k] - t[('noise', ds)][k])) for ds in DATASETS)
                      + f" & {num(100 * (mean[('clean', k)] - mean[('noise', k)]))} \\\\")
    content = "\n".join(["\\begin{tabular}{@{}c@{}}", tabular("l" + "c" * 6, top, "3pt"), "\\\\ \\noalign{\\vskip 8pt}",
                         tabular("l" + "r" * (len(DATASETS) + 1), bottom, "3pt"), "\\end{tabular}"])
    write(out, "tab_aglmf_eq.tex", tbl(caption, "tab:aglmf_eq", content))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(Path(__file__).resolve().parents[1] / "results_rev1"))
    ap.add_argument("--out", required=True, help="folder for the .tex table fragments")
    ap.add_argument("--figures", required=True, help="folder for the figures")
    args = ap.parse_args()
    R = Path(args.results); A = R / "analysis"; out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    table_main(A, out)
    table_metrics(R, A, out)
    table_rules(A, out, MAIN_RULES, "tab_rules.tex", "tab:rules",
                "Mean ACC of the weighting rules at $\\lambda=1$ on clean data (ten seeds). At this value the graph "
                "update is essentially idle (Proposition~\\ref{prop:threshold} and Section~\\ref{subsec:ablation}), so the table compares the weights alone. "
                "Inv. residual: the inverse-residual rule of AGLMF, applied to the energy-scaled residual, which at this "
                "$\\lambda$ gives the same partitions as the tempered rule of Table~\\ref{tab:rules_other}; quadratic: the "
                "squared-$\\ell_2$ rule.")
    table_rules(A, out, OTHER_RULES, "tab_rules_other.tex", "tab:rules_other",
                "Mean ACC of the further rules of \\ref{app:rules} at $\\lambda=1$ on clean data "
                "(ten seeds).")
    table_ablation(R, A, out)
    table_noise(R, out)
    table_temperature(A, out)
    table_ranks(A, out)
    table_aloi(R, A, out)
    if glob.glob(str(R / "runs_base_*.csv")):
        table_baselines(R, A, out)
    if glob.glob(str(R / "runs_aglmfeq_*.csv")) and glob.glob(str(R / "runs_aglmfeqnoise_*.csv")):
        table_aglmf_eq(R, A, out)
    copy_figures(A, Path(args.figures))


if __name__ == "__main__":
    main()
