"""Convergence of AGLMFW: objective traces, monotone descent and weight trajectories.

Reads the seed-1 traces that run_experiments.m saves for every configuration,
results_rev1/trace/<tag>_<dataset>_<rule>_lam<lambda>_noise<0|1>.mat (fields obj, alpha, loss,
iters, time), for the main runs of one model version (tags <prefix>_<dataset>, clean, and
noise_<prefix>_<dataset>, with the noise view), and the run files for the iteration counts of
all seeds.

Reports:
  * per rule, the largest relative rise of the objective J between consecutive iterations over
    all datasets and lambdas. For the variational rules (Uniform, Entropy, Sparsemax, Quadratic,
    Entmax15) every block update is an exact minimiser or a majorise-minimise step, so J should
    never rise (Proposition 3.2); for EntropyAdaptive this holds once its temperature is frozen
    (from iteration adaptIters + 1 = 11). The heuristic and online rules carry no such guarantee.
  * per rule, the share of runs (all seeds) that stop before the iteration cap, and the median
    number of iterations.
Figures: the relative decrease of the objective per iteration for the variational rules, with the
stopping tolerance (lambda = 10, where the graph update is active), and the weight trajectories
with the noise view (3sources, lambda = 1).

Usage (from the AGLMFW folder):  python3 analysis/convergence.py [--prefix v3]
Outputs: results_rev1/analysis/convergence_<prefix>/
"""
import argparse
import glob
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42   # embed TrueType fonts, not Type 3, in the PDFs
# No creation date in the PDFs: it carries the local time zone into the blind manuscript, and the
# figures stay byte-identical when their data do not change.
PDF_META = {"CreationDate": None}
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MultipleLocator  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.io import loadmat  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results_rev1"
DATASETS = ["3sources", "BRCA", "CESC", "COIL20", "NGs", "NUS", "ORL", "Scene", "Yale"]
VARIATIONAL = ["Uniform", "Entropy", "Sparsemax", "Quadratic", "Entmax15", "EntropyAdaptive"]
HEURISTIC = ["InverseResidual", "Power", "Dirichlet", "Tempered"]
ONLINE = ["Hedge", "EntropyAdam", "UCB"]
RULES = VARIATIONAL + HEURISTIC + ONLINE
ADAPT_ITERS = 10          # EntropyAdaptive re-targets its temperature during these iterations
MAX_ITER = 100
# names as the paper writes them, for the figures
SHOW = {"Uniform": "Uniform", "Entropy": "Entropy", "Quadratic": "Quadratic", "Entmax15": "Tsallis-1.5",
        "Hedge": "Hedge"}
DS_SHOW = {"3sources": "3Sources", "COIL20": "COIL-20"}
GRID = {"axis": "y", "color": "0.9", "lw": 0.6}     # light horizontal lines, as in temperature_sensitivity.py
NAME = re.compile(r"^(?P<tag>.+?)_(?P<ds>" + "|".join(DATASETS) + r")_(?P<rule>[A-Za-z0-9]+)"
                  r"_lam(?P<lam>[0-9.eE+-]+)_noise(?P<nv>[01])\.mat$")


def load_traces(prefix: str) -> pd.DataFrame:
    """One row per trace of the main runs of this version (clean and with the noise view)."""
    ok_tag = re.compile(rf"^(noise_)?{re.escape(prefix)}_(" + "|".join(DATASETS) + r")(_r)?$")
    rows = []
    for f in sorted(glob.glob(str(RESULTS / "trace" / "*.mat"))):
        m = NAME.match(Path(f).name)
        if not m or not ok_tag.match(m["tag"]) or m["rule"] not in RULES:
            continue
        t = loadmat(f, squeeze_me=True, struct_as_record=False)["trace"]
        obj = np.atleast_1d(np.asarray(t.obj, dtype=float))
        alpha = np.atleast_2d(np.asarray(t.alpha, dtype=float))
        rows.append({"dataset": m["ds"], "rule": m["rule"], "lambda": float(m["lam"]),
                     "noise": int(m["nv"]), "obj": obj, "alpha": alpha})
    d = pd.DataFrame(rows)
    # a configuration can have two traces when its job was split across processes (identical)
    return d.drop_duplicates(subset=["dataset", "rule", "lambda", "noise"]) if not d.empty else d


def max_rel_rise(obj: np.ndarray, start: int = 1) -> float:
    """Largest (J_t - J_{t-1}) / |J_{t-1}| over t >= start (0-based); negative means always fell."""
    if len(obj) <= start:
        return np.nan
    prev, cur = obj[start - 1:-1], obj[start:]
    return float(np.max((cur - prev) / np.abs(prev)))


def iteration_stats(prefix: str) -> pd.DataFrame:
    frames = []
    for pat in (f"runs_{prefix}_*.csv", f"runs_noise_{prefix}_*.csv"):
        for f in sorted(glob.glob(str(RESULTS / pat))):
            x = pd.read_csv(f)
            if not x.empty:
                frames.append(x)
    d = pd.concat(frames, ignore_index=True).drop_duplicates(
        subset=["dataset", "rule", "lambda", "seed", "noiseView"])
    g = d.groupby("rule")["iters"]
    return pd.DataFrame({"runs": g.size(), "stopped before the cap (%)": 100 * g.apply(lambda s: (s < MAX_ITER).mean()),
                         "median iterations": g.median()}).reindex(RULES)


def plot_objective(tr: pd.DataFrame, out: Path) -> None:
    """Fig. 8: the relative decrease of J per iteration, one file per dataset (objective_traces_a.pdf to
    _d.pdf), set two by two in the manuscript with LaTeX sub-captions that name the datasets. Each panel
    is drawn at its printed size (0.49 of the 5-inch text width) with the same axes box and the same
    axis limits (the union of the four, as shared axes gave in one figure); both axes are named on every
    panel, and the legend is in the first. The y axis shows log10 of the
    relative decrease, for display only, so that its ticks are plain integers (-6 is the stopping
    tolerance of 1e-6); the plotted values are the same as on a log scale."""
    shown = ["3sources", "CESC", "COIL20", "Scene"]
    rules = ["Uniform", "Entropy", "Quadratic", "Entmax15"]
    hot = matplotlib.colormaps["hot"]        # same colours as in temperature_sensitivity.py
    styles = {"Uniform": ("0.5", "-"), "Entropy": (hot(0.18), "--"), "Quadratic": (hot(0.34), "-."),
              "Entmax15": (hot(0.60), ":")}
    panels = []
    for ds in shown:
        fig = plt.figure(figsize=(2.45, 1.8))
        ax = fig.add_axes((0.21, 0.2, 0.76, 0.76))
        for rule in rules:
            r = tr[(tr["dataset"] == ds) & (tr["rule"] == rule) & (tr["lambda"] == 10.0) & (tr["noise"] == 0)]
            if r.empty:
                continue
            obj = r.iloc[0]["obj"]
            dec = (obj[:-1] - obj[1:]) / np.abs(obj[:-1])       # relative decrease per iteration
            it = np.arange(2, len(obj) + 1)
            keep = dec > 0
            colour, ls = styles[rule]
            ax.plot(it[keep], np.log10(dec[keep]), color=colour, ls=ls, lw=1.4, label=SHOW[rule])
        ax.axhline(-6, color="0.3", lw=0.7, ls=":")
        ax.text(0.03, np.log10(1.3e-6), "stopping tolerance", transform=ax.get_yaxis_transform(), ha="left",
                va="bottom", fontsize=6.5)            # bottom left, where no curve reaches
        ax.tick_params(labelsize=7)
        ax.yaxis.set_major_locator(MultipleLocator(1))      # one tick per power of ten: -6, -5, ..., -1
        ax.grid(**GRID)
        ax.set_axisbelow(True)
        panels.append((fig, ax))
    ylo = min(ax.get_ylim()[0] for _, ax in panels); yhi = max(ax.get_ylim()[1] for _, ax in panels)
    xlo = min(ax.get_xlim()[0] for _, ax in panels); xhi = max(ax.get_xlim()[1] for _, ax in panels)
    for i, (fig, ax) in enumerate(panels):
        ax.set_ylim(ylo, yhi)
        ax.set_xlim(xlo, xhi)
        ax.set_ylabel(r"$\log_{10}$ relative decrease", fontsize=8)
        ax.set_xlabel("iteration", fontsize=8)
        if i == 0:
            ax.legend(fontsize=7, frameon=False, loc="upper right")
        fig.savefig(out / f"objective_traces_{'abcd'[i]}.pdf", metadata=PDF_META)
        plt.close(fig)


def plot_weights(tr: pd.DataFrame, out: Path, ds: str = "3sources") -> None:
    """Fig. 9: the weights over the iterations with the noise view, one file per rule
    (weight_trajectories_noise_a.pdf to _c.pdf), set side by side in the manuscript with LaTeX
    sub-captions that name the rules, under a strip with the legend (weight_trajectories_noise_legend.pdf).
    Each panel is drawn at its printed size (0.32 of the 5-inch text width) with the same axes box and
    the same y range (the union of the three, as a shared y axis gave in one figure), and both axes are
    named on every panel."""
    rules = ["Entropy", "Quadratic", "Hedge"]
    hot = matplotlib.colormaps["hot"]        # real views in hot shades, the noise view black and dashed
    panels, handles, labels = [], None, None
    for rule in rules:
        r = tr[(tr["dataset"] == ds) & (tr["rule"] == rule) & (tr["lambda"] == 1.0) & (tr["noise"] == 1)]
        if r.empty:
            panels.append(None)
            continue
        fig = plt.figure(figsize=(1.6, 1.85))
        ax = fig.add_axes((0.27, 0.22, 0.69, 0.74))
        a = r.iloc[0]["alpha"]
        it = np.arange(1, a.shape[0] + 1)
        V = a.shape[1]
        for v in range(V - 1):
            ax.plot(it, a[:, v], color=hot(0.18 + 0.42 * v / max(V - 2, 1)), lw=1.4, label=f"view {v + 1}")
        ax.plot(it, a[:, -1], color="black", ls="--", lw=1.6, label="noise view")
        ax.axhline(1.0 / V, color="0.3", lw=0.7, ls=":")       # as the stopping tolerance in Fig. 8
        ax.set_xlabel("iteration", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.yaxis.set_major_locator(MultipleLocator(0.1))
        ax.grid(**GRID)
        ax.set_axisbelow(True)
        if handles is None:
            handles, labels = ax.get_legend_handles_labels()
        panels.append((fig, ax))
    present = [p for p in panels if p]
    ylo = min(ax.get_ylim()[0] for _, ax in present); yhi = max(ax.get_ylim()[1] for _, ax in present)
    for i, p in enumerate(panels):
        if not p:
            continue
        fig, ax = p
        ax.set_ylim(ylo, yhi)
        ax.set_ylabel("view weight", fontsize=8)              # the caption names the dataset
        fig.savefig(out / f"weight_trajectories_noise_{'abc'[i]}.pdf", metadata=PDF_META)
        plt.close(fig)
    lf = plt.figure(figsize=(5.0, 0.24))                     # the legend, one strip above the panels
    lf.legend(handles, labels, loc="center", ncol=len(labels), fontsize=6.5, frameon=False,
              handlelength=1.8, columnspacing=1.2)
    lf.savefig(out / "weight_trajectories_noise_legend.pdf", metadata=PDF_META)
    plt.close(lf)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="v3")
    args = ap.parse_args()
    out = RESULTS / "analysis" / f"convergence_{args.prefix}"
    out.mkdir(parents=True, exist_ok=True)

    tr = load_traces(args.prefix)
    if tr.empty:
        print("no traces found")
        return
    tr["rise"] = [max_rel_rise(o, ADAPT_ITERS if r == "EntropyAdaptive" else 1) for o, r in zip(tr["obj"], tr["rule"])]
    g = tr.groupby("rule")["rise"]
    mono = pd.DataFrame({"traces": g.size(), "largest relative rise of J": g.max(),
                         "traces where J ever rises (> 1e-9)": g.apply(lambda s: int((s > 1e-9).sum()))}).reindex(RULES)
    kinds = ["variational"] * len(VARIATIONAL) + ["heuristic"] * len(HEURISTIC) + ["online"] * len(ONLINE)
    mono.insert(0, "kind", pd.Series(kinds, index=mono.index))
    mono.to_csv(out / "monotone_descent.csv")
    its = iteration_stats(args.prefix)
    its.to_csv(out / "iterations.csv")

    report = [f"traces: {len(tr)} (seed 1 of every configuration; clean and with the noise view)", "",
              "Monotone descent of the objective J (EntropyAdaptive from iteration 11, after its temperature is frozen)",
              mono.to_string(float_format=lambda x: f"{x:.2e}"), "",
              f"Iterations over all seeds (cap {MAX_ITER}, tolerance 1e-6 on the relative change of J)",
              its.to_string(float_format=lambda x: f"{x:.1f}"), ""]
    plot_objective(tr, out)
    plot_weights(tr, out)
    text = "\n".join(report) + "\n"
    (out / "report.txt").write_text(text)
    print(text)
    print(f"outputs in {out}")


if __name__ == "__main__":
    main()
