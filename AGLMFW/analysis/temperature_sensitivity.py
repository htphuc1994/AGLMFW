"""Temperature sensitivity of the weighting rules under the corrected model (v3).

Reads the sweep of run_temperature_sweep.sh (results_rev1/runs_tsens_v3_*.csv, clean, and
runs_tsens_noise_v3_*.csv, with the pure-noise view), all at lambda = 1, where the v3 graph update
is idle and only the weighting acts. Four rule families, each with its own temperature:
  Entropy    tau     soft-min                         larger = flatter weights
  Quadratic  gamma   L2 regulariser (Sparsemax = 0.5) larger = flatter weights
  Entmax15   tauEnt  Tsallis 1.5                      larger = flatter weights
  Hedge      eta     online exponentiated weights     larger = sharper weights (plotted as 1/eta)
Points at the default temperatures (Quadratic gamma = 0.05, Sparsemax as gamma = 0.5, Hedge
eta = 0.5) and uniform weights, all at lambda = 1, are added from the main v3 grid
(runs_v3_*, runs_noise_v3_*) when present.

For each family and temperature: mean ACC over the datasets (clean and with the noise view), the
normalised entropy of the clean weights (1 = uniform, 0 = a single view), and the noise view's
weight relative to its uniform share. The temperature can also be chosen without labels: for each
family and dataset, the sweep value whose partitions have the lowest mean Ncut on the uniform
average of the input graphs (as in select_and_test.py) is compared with the default and the best
value in hindsight.

Usage (from the AGLMFW folder):  python3 analysis/temperature_sensitivity.py
Outputs: results_rev1/analysis/temperature_v3/ (CSV tables, report.txt, temperature_sensitivity.pdf,
accuracy_vs_temperature_a.pdf and _b.pdf, the two panels of Fig. 6, and accuracy_vs_sharpness_a.pdf
and _b.pdf, those of Fig. 7)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42   # embed TrueType fonts, not Type 3, in the PDFs
# No creation date in the PDFs: it carries the local time zone into the blind manuscript, and the
# figures stay byte-identical when their data do not change.
PDF_META = {"CreationDate": None}
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from scipy.io import loadmat  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from select_and_test import ncut, parse_alpha, read_many  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results_rev1"
DATA = Path(__file__).resolve().parents[2] / "datasets"
OUT = RESULTS / "analysis" / "temperature_v3"
FAMILIES = {"Entropy": "tau", "Quadratic": "gamma", "Entmax15": "tauEnt", "Hedge": "eta"}
DEFAULTS = {"Entropy": 0.1, "Quadratic": 0.05, "Entmax15": 1.0, "Hedge": 0.5}
LABELS = {"Entropy": r"Entropy ($\tau$)", "Quadratic": r"Squared $\ell_2$ ($\gamma$)",
          "Entmax15": r"Tsallis-1.5 ($\tau$)", "Hedge": r"Hedge ($1/\eta$)"}   # names as in the paper
MARKERS = {"Entropy": "o", "Quadratic": "s", "Entmax15": "^", "Hedge": "D"}
# Colours from matplotlib's "hot" map, sampled where they stay distinct (also for colour-blind readers)
# and visible on white; the same rule has the same colour in every figure. Uniform weights, a
# reference, are grey.
HOT = matplotlib.colormaps["hot"]
SHADES = {"Entropy": HOT(0.18), "Quadratic": HOT(0.34), "Entmax15": HOT(0.60), "Hedge": HOT(0.0)}
UNIFORM_COLOUR = "0.5"


def hyper_dict(s: str) -> dict:
    out = {}
    for part in str(s).split(";"):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k] = v
    return out


def temperature(row) -> float:
    return float(hyper_dict(row["hyper"])[FAMILIES[row["rule"]]])


def add_weight_stats(d: pd.DataFrame) -> pd.DataFrame:
    a = d["alpha"].map(parse_alpha)
    d = d.copy()
    d["V"] = a.map(len)
    d["w_noise_rel"] = [x[-1] * len(x) for x in a]
    d["H_norm"] = [float(-(x[x > 0] * np.log(x[x > 0])).sum() / np.log(len(x))) for x in a]
    return d


def load(noise: bool) -> pd.DataFrame:
    """Sweep runs plus the default points from the main grid, with a 'temp' column."""
    tag = "tsens_noise_v3" if noise else "tsens_v3"
    d = read_many(RESULTS, f"runs_{tag}_*.csv")
    if not d.empty:
        d = d[d["rule"].isin(list(FAMILIES))].copy()
        d["temp"] = d.apply(temperature, axis=1)
        d["source"] = "sweep"
    main = read_many(RESULTS, f"runs_{'noise_v3' if noise else 'v3'}_*.csv")
    extra = []
    if not main.empty:
        m = main[main["lambda"] == 1.0]
        for rule, t in DEFAULTS.items():
            g = m[m["rule"] == rule].copy()
            if not g.empty:
                g["temp"] = t
                extra.append(g)
        g = m[m["rule"] == "Sparsemax"].copy()
        if not g.empty:
            g["rule"], g["temp"] = "Quadratic", 0.5
            extra.append(g)
        g = m[m["rule"] == "Uniform"].copy()
        if not g.empty:
            g["temp"] = np.inf
            extra.append(g)
    if extra:
        e = pd.concat(extra, ignore_index=True)
        e["source"] = "main grid"
        d = pd.concat([d, e], ignore_index=True) if not d.empty else e
    if d.empty:
        return d
    # a temperature present in both the sweep and the main grid is kept once (the sweep's)
    d = d.sort_values("source", ascending=False).drop_duplicates(subset=["dataset", "rule", "temp", "seed"])
    return add_weight_stats(d)


def by_temp(d: pd.DataFrame, value: str, datasets: list) -> pd.DataFrame:
    """Rows = (family, temperature), columns = datasets, plus the mean over the datasets given."""
    t = d.groupby(["rule", "temp", "dataset"])[value].mean().unstack("dataset")
    t = t.reindex(columns=datasets)
    t["mean"] = t[datasets].mean(axis=1, skipna=False)
    order = [r for r in list(FAMILIES) + ["Uniform"] if r in t.index.get_level_values("rule")]
    return t.reindex(order, level="rule")


def ncut_choice(d: pd.DataFrame, noise: bool) -> pd.DataFrame:
    """ACC of the sweep temperature that Ncut selects without labels, per family and dataset."""
    tag = "tsens_noise_v3" if noise else "tsens_v3"
    labfiles = sorted(RESULTS.glob(f"labels_{tag}_*.csv"))
    if not labfiles:
        return pd.DataFrame()
    rows = []
    for f in labfiles:
        with open(f) as fh:
            for line in fh:
                r = line.rstrip("\n").split(",")
                if len(r) < 8 or r[2] not in FAMILIES:
                    continue
                rows.append({"dataset": r[0], "rule": r[2], "seed": int(r[4]),
                             "temp": float(hyper_dict(r[6])[FAMILIES[r[2]]]),
                             "labels": np.array([int(x) for x in r[7].split(";") if x])})
    lab = pd.DataFrame(rows).drop_duplicates(subset=["dataset", "rule", "temp", "seed"])
    lab = lab[lab["dataset"].isin(d["dataset"].unique())]
    out = []
    for ds, g in lab.groupby("dataset"):
        cache = loadmat(str(RESULTS / "cache" / f"{ds}_noise{int(noise)}.mat"))
        graphs = [sp.csr_matrix(x) for x in cache["SsSparse"].ravel()]
        w_uni = sum(graphs) / len(graphs)
        m = loadmat(str(DATA / f"{ds}.mat"))
        k = len(np.unique(m["gt"] if "gt" in m else m["Y"]))
        for (rule, t), gg in g.groupby(["rule", "temp"]):
            nc = [ncut(w_uni, x, k) for x in gg["labels"]]
            found = np.mean([len(np.unique(x)) for x in gg["labels"]])
            out.append({"dataset": ds, "rule": rule, "temp": t, "ncut": float(np.mean(nc)),
                        "degenerate": found < 0.5 * k})
    crit = pd.DataFrame(out)
    acc = d[d["source"] == "sweep"].groupby(["dataset", "rule", "temp"])["ACC"].mean().reset_index()
    crit = crit.merge(acc, on=["dataset", "rule", "temp"], how="inner").dropna(subset=["ACC"])
    res = []
    for (ds, rule), g in crit.groupby(["dataset", "rule"]):
        ok = g[~g["degenerate"]]
        pick = ok.loc[ok["ncut"].idxmin()] if not ok.empty else None
        best = g.loc[g["ACC"].idxmax()]
        dflt = d[(d["dataset"] == ds) & (d["rule"] == rule) & (d["temp"] == DEFAULTS[rule])]["ACC"]
        res.append({"dataset": ds, "rule": rule,
                    "ncut_temp": pick["temp"] if pick is not None else np.nan,
                    "ncut_ACC": pick["ACC"] if pick is not None else np.nan,
                    "default_ACC": dflt.mean() if len(dflt) else np.nan,
                    "best_temp": best["temp"], "best_ACC": best["ACC"]})
    return pd.DataFrame(res)


def fmt(t: pd.DataFrame, nd: int = 3) -> str:
    return t.to_string(float_format=lambda x: f"{x:.{nd}f}")


def plot(clean: pd.DataFrame, noisy: pd.DataFrame, datasets: dict, path: Path) -> None:
    panels = [("ACC, clean data", clean, "ACC", datasets["clean"]),
              ("ACC with a pure-noise view", noisy, "ACC", datasets["noise"]),
              ("noise-view weight / uniform share", noisy, "w_noise_rel", datasets["noise"])]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2))
    for ax, (title, d, val, dsets) in zip(axes, panels):
        if d.empty:
            ax.set_visible(False)
            continue
        t = d[d["dataset"].isin(dsets)].groupby(["rule", "temp", "dataset"])[val].mean().unstack("dataset")
        t = t.reindex(columns=dsets).mean(axis=1, skipna=False)
        for rule in FAMILIES:
            if rule not in t.index.get_level_values("rule"):
                continue
            s = t.loc[rule].dropna()
            s = s[np.isfinite(s.index)]
            x = 1.0 / s.index.to_numpy(dtype=float) if rule == "Hedge" else s.index.to_numpy(dtype=float)
            o = np.argsort(x)
            ax.plot(x[o], s.to_numpy(dtype=float)[o], marker=MARKERS[rule], color=SHADES[rule],
                    lw=1.2, ms=4, label=LABELS[rule])
        if val == "w_noise_rel":
            ref = 1.0
        elif "Uniform" in t.index.get_level_values("rule"):
            ref = float(t.loc["Uniform"].iloc[0])
        else:
            ref = np.nan
        if np.isfinite(ref):
            ax.axhline(ref, color="black", lw=0.8, ls="--")
            ax.text(0.98, ref, "uniform", transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=7)
        ax.set_xscale("log")
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("temperature (flatter weights to the right)", fontsize=8)
        ax.tick_params(labelsize=7)
    axes[0].legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, metadata=PDF_META)
    plt.close(fig)


def spread(y: np.ndarray, gap: float) -> np.ndarray:
    """The positions moved apart, as little as possible, until neighbours are at least a gap apart."""
    order, z = np.argsort(y), np.array(y, float)
    for _ in range(200):
        for i, j in zip(order[:-1], order[1:]):
            short = gap - (z[j] - z[i])
            if short > 1e-6:
                z[i], z[j] = z[i] - short / 2, z[j] + short / 2
    return z


def plot_temperature(clean: pd.DataFrame, noisy: pd.DataFrame, datasets: dict, out: Path) -> None:
    """Accuracy against the temperature itself (the learning rate for Hedge): one line per rule family.

    (a) Clean data, (b) with the noise view; mean ACC over the datasets at the six values of the sweep
    and at each default, which a ring marks. The dashed line is uniform weights. The lines are named at
    their left ends, where they are furthest apart, so the accuracy axis is on the right. Files, size
    and axes box as in plot_sharpness."""
    ticks = [0.01, 0.03, 0.1, 0.3, 1, 3]
    for name, d, dsets in (("accuracy_vs_temperature_a.pdf", clean, datasets["clean"]),
                           ("accuracy_vs_temperature_b.pdf", noisy, datasets["noise"])):
        if d.empty or not dsets:
            continue
        acc = by_temp(d, "ACC", dsets)["mean"]
        fig = plt.figure(figsize=(2.45, 2.35))
        ax = fig.add_axes((0.255, 0.17, 0.605, 0.765))
        ax.set_xscale("log")
        ax.set_xlim(0.0088, 3.6)
        ax.set_ylim(0.614, 0.7245)
        uniform = float(acc.loc["Uniform"].iloc[0])
        ax.axhline(uniform, color=UNIFORM_COLOUR, lw=1.0, ls=(0, (4, 2)), zorder=1)
        names, starts = ["Uniform"], [uniform]
        for rule in FAMILIES:
            s = acc.loc[rule]
            s = s[[t in ticks or t == DEFAULTS[rule] for t in s.index]].sort_index()
            ax.plot(s.index, s, marker=MARKERS[rule], markevery=[t in ticks for t in s.index], color=SHADES[rule],
                    lw=1.3, ms=3.5, zorder=3)
            ax.plot([DEFAULTS[rule]], [s[DEFAULTS[rule]]], marker="o", ms=7.5, mfc="none", mec=SHADES[rule],
                    mew=0.9, ls="none", zorder=4)
            names.append(LABELS[rule].split(" (")[0])
            starts.append(s.iloc[0])
        points = ax.get_window_extent().height * 72 / fig.dpi / np.diff(ax.get_ylim())[0]   # points per unit of ACC
        for label, y, z in zip(names, starts, spread(np.array(starts) * points, 7.6) / points):
            ax.annotate(label, (0, z), xycoords=("axes fraction", "data"), xytext=(-3, 0), textcoords="offset points",
                        ha="right", va="center", fontsize=7, color="0.35" if label == "Uniform" else "black")
        ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
        ax.minorticks_off()
        ax.yaxis.tick_right()
        ax.yaxis.set_label_position("right")
        ax.set_yticks(np.arange(0.62, 0.725, 0.02))
        ax.grid(axis="y", color="0.9", lw=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "left", "right"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("0.6")
        ax.tick_params(labelsize=7, color="0.6", length=2.5)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel(r"temperature $\tau$ or $\gamma$, learning rate $\eta$", fontsize=8)
        ax.annotate("ACC", (1, ax.get_yticks()[-1]), xycoords=("axes fraction", "data"), xytext=(3.5, 8),
                    textcoords="offset points", va="center", fontsize=7)
        # the key, in the empty lower middle of the panel: the ring, and the direction of sharper weights
        ax.plot([0.055], [0.67], marker="o", ms=6, mfc="none", mec="0.35", mew=0.9, ls="none")
        ax.text(0.078, 0.67, "default value", fontsize=6.5, color="0.35", va="center")
        arrow = dict(arrowstyle="-|>,head_width=0.16,head_length=0.32", color="0.35", lw=0.9, shrinkA=1, shrinkB=0)
        for text, y, tail, head in (("sharper", 0.63, 0.031, 0.0165), ("Hedge: sharper", 0.6475, 1.75, 3.3)):
            ax.annotate(text, (head, y), (tail, y), arrowprops=arrow, fontsize=6.5, color="0.35", va="center",
                        ha="left" if head < tail else "right")
        fig.savefig(out / name, metadata=PDF_META)
        plt.close(fig)


def plot_sharpness(clean: pd.DataFrame, noisy: pd.DataFrame, datasets: dict, out: Path) -> None:
    """Accuracy against how sharp the weights are: the rule families on one axis.

    (a) Mean clean ACC against the mean normalised entropy of the clean weights. (b) Mean ACC with the
    noise view against the noise view's weight relative to its uniform share. One point per family and
    temperature; uniform weights are the star. Each panel is its own file (accuracy_vs_sharpness_a.pdf
    and _b.pdf), set side by side in the manuscript with LaTeX sub-captions; both are drawn at their
    printed size (0.49 of the 5-inch text width), with the same axes box, so that they line up."""
    panels = [("accuracy_vs_sharpness_a.pdf", clean, "H_norm", "normalised entropy of the weights",
               "ACC, clean data", datasets["clean"]),
              ("accuracy_vs_sharpness_b.pdf", noisy, "w_noise_rel", "noise-view weight / uniform share",
               "ACC with a noise view", datasets["noise"])]
    for name, d, xval, xlab, ylab, dsets in panels:
        if d.empty or not dsets:
            continue
        fig = plt.figure(figsize=(2.45, 2.35))
        ax = fig.add_axes((0.21, 0.17, 0.76, 0.8))
        g = d[d["dataset"].isin(dsets)].groupby(["rule", "temp", "dataset"])[[xval, "ACC"]].mean()
        g = g.groupby(["rule", "temp"]).mean()
        for rule in list(FAMILIES) + ["Uniform"]:
            if rule not in g.index.get_level_values("rule"):
                continue
            s = g.loc[rule].sort_values(xval)
            if rule == "Uniform":
                ax.plot(s[xval], s["ACC"], marker="*", ms=8, color=UNIFORM_COLOUR, ls="none", label="Uniform")
            else:
                ax.plot(s[xval], s["ACC"], marker=MARKERS[rule], color=SHADES[rule], lw=1.3, ms=3.5,
                        label=LABELS[rule].split(" (")[0])
        ax.set_xlabel(xlab, fontsize=8)
        ax.set_ylabel(ylab, fontsize=8)
        ax.tick_params(labelsize=7)
        if name.endswith("_a.pdf"):
            ax.legend(fontsize=6.5, frameon=False, loc="lower right", handlelength=1.8)
        fig.savefig(out / name, metadata=PDF_META)
        plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    clean, noisy = load(False), load(True)
    if clean.empty and noisy.empty:
        print("no sweep results yet")
        return
    report, used = [], {}
    for name, d in (("clean", clean), ("noise", noisy)):
        if d.empty:
            continue
        sw = d[d["source"] == "sweep"]
        full = sorted(sw["dataset"].unique())
        # datasets with every sweep setting present (10 seeds each)
        need = sw.groupby(["rule", "temp"]).ngroups
        complete = [ds for ds in full if sw[sw["dataset"] == ds].groupby(["rule", "temp"]).ngroups == need
                    and sw[sw["dataset"] == ds].groupby(["rule", "temp"])["seed"].nunique().min() == 10]
        used[name] = complete
        report.append(f"{name}: {len(sw)} sweep runs; datasets complete: {', '.join(complete)}"
                      + (f"; incomplete: {', '.join(sorted(set(full) - set(complete)))}" if set(full) - set(complete) else ""))
    report.append("")

    if not clean.empty:
        t = by_temp(clean, "ACC", used.get("clean", []))
        t.to_csv(OUT / "acc_clean.csv")
        report += ["Mean ACC on clean data at lambda = 1, by rule family and temperature "
                   "(temp = inf is uniform weights; Hedge's temperature is eta, larger = sharper)", fmt(t), ""]
        h = by_temp(clean, "H_norm", used.get("clean", []))
        h.to_csv(OUT / "weight_entropy_clean.csv")
        report += ["Normalised entropy of the clean weights (1 = uniform, 0 = a single view)", fmt(h, 2), ""]
    if not noisy.empty:
        t = by_temp(noisy, "ACC", used.get("noise", []))
        t.to_csv(OUT / "acc_noise.csv")
        report += ["Mean ACC with the pure-noise view at lambda = 1", fmt(t), ""]
        w = by_temp(noisy, "w_noise_rel", used.get("noise", []))
        w.to_csv(OUT / "noise_weight.csv")
        report += ["Noise-view weight / uniform share", fmt(w, 2), ""]

    for name, d in (("clean", clean), ("noise", noisy)):
        if d.empty or not used.get(name):
            continue
        c = ncut_choice(d[d["dataset"].isin(used[name])], name == "noise")
        if c.empty:
            continue
        c.to_csv(OUT / f"ncut_temperature_{name}.csv", index=False)
        s = c.groupby("rule")[["default_ACC", "ncut_ACC", "best_ACC"]].mean().reindex(list(FAMILIES))
        report += [f"Choosing the temperature without labels ({name}): mean ACC over "
                   f"{len(used[name])} datasets at the default temperature, at the sweep value with the "
                   "lowest Ncut, and at the best sweep value in hindsight", fmt(s), "",
                   "Temperatures chosen by Ncut", fmt(c.pivot(index="rule", columns="dataset", values="ncut_temp"), 2), ""]

    dsets = {"clean": used.get("clean", []), "noise": used.get("noise", [])}
    plot(clean, noisy, dsets, OUT / "temperature_sensitivity.pdf")
    plot_temperature(clean, noisy, dsets, OUT)
    plot_sharpness(clean, noisy, dsets, OUT)
    text = "\n".join(report) + "\n"
    print(text)
    if (OUT / "report.txt").exists() and not list(RESULTS.glob("labels_tsens_v3_*.csv")):
        print("no partitions (labels_tsens_v3_*.csv), so the stored report.txt, which includes the choice by Ncut, is kept")
    else:
        (OUT / "report.txt").write_text(text)
    print(f"outputs in {OUT}")


if __name__ == "__main__":
    main()
