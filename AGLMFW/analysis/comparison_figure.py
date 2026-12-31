"""Fig. 5 of the manuscript: the accuracy of AGLMFW, configured without labels, minus that of the
original AGLMF, in points, on clean data (panel a) and with the appended pure-noise view (panel b).

One horizontal bar per dataset: dark red to the right where AGLMFW is more accurate, orange to the
left where it is less accurate. A solid bar with a triangle is a significant difference, a pale bar
is not. The thin line spans one standard deviation of the paired per-seed differences on either
side: a spread, not a confidence interval, so it can cross zero under a significant difference
(3Sources on clean data, where all ten seeds favour AGLMFW). The last bar is the mean over the nine
datasets, which is not tested.

The figure and tab_main.tex (make_tables.py) share one source: the differences and p-values of
results_rev1/analysis/{v3,noise_v3}/selection.csv, written by select_and_test.py, and the same rule
for the markers. The per-seed runs add the standard deviations, and must reproduce the differences.

Usage (from the AGLMFW folder):  python3 analysis/comparison_figure.py
Outputs: results_rev1/analysis/comparison/accuracy_difference_a.pdf and _b.pdf, copied into the
manuscript by make_tables.py, and accuracy_difference.csv, the values drawn
"""
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_tables import DATASETS, DOWN, DS_NAME, UP, mark, runs, selected_runs  # noqa: E402
from overview_figure import EDGE, FRAME, HOT, PDF_META, plt, tint  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results_rev1"
A = RESULTS / "analysis"
OUT = A / "comparison"
PANELS = {"a": ("v3", "runs_aglmf_*.csv"), "b": ("noise_v3", "runs_aglmfnoise_*.csv")}
SEEDS = 10
AHEAD, BEHIND = HOT(0.18), HOT(0.60)            # dark red and orange, as in the other figures
GLYPH = {UP: "\u25b2", DOWN: "\u25bd", "": ""}  # the markers of the tables
XLIM = (-6.6, 11.4)                             # points; the same in both panels
BAR, MEAN_ROW = 0.62, 9.45                      # bar height, and the mean's row below the rule


def differences(panel: str) -> pd.DataFrame:
    """Per dataset: the mean difference, the standard deviation over the paired seeds, p and the marker."""
    prefix, pattern = PANELS[panel]
    sel = pd.read_csv(A / prefix / "selection.csv").set_index("dataset")
    mine, base = selected_runs(RESULTS, A, prefix), runs(RESULTS, pattern)
    rows = []
    for ds in DATASETS:
        b = base[base.dataset == ds].drop_duplicates(subset=["seed"]).set_index("seed")["ACC"]
        d = (mine[ds] - b).dropna()
        diff, p = sel.loc[ds, "vs_AGLMF_diff"], sel.loc[ds, "vs_AGLMF_p"]
        if len(d) != SEEDS or abs(d.mean() - diff) > 1e-9:
            raise ValueError(f"{ds} ({prefix}): the per-seed runs do not reproduce selection.csv")
        rows.append(dict(panel=panel, dataset=DS_NAME[ds], points=100 * diff, sd=100 * d.std(), p=p,
                         marker=GLYPH[mark(diff, p)]))
    rows.append(dict(panel=panel, dataset="Mean", points=sum(r["points"] for r in rows) / len(rows), marker=""))
    return pd.DataFrame(rows)


def signed(x: float) -> str:
    """One decimal, halves rounded up in size, with an explicit sign and a typographic minus."""
    r = Decimal(f"{abs(x):.6f}").quantize(Decimal("0.1"), ROUND_HALF_UP)
    return ("\u2212" if x < 0 else "+") + str(r)


def draw(t: pd.DataFrame, path: Path) -> None:
    fig = plt.figure(figsize=(2.45, 2.35))
    ax = fig.add_axes((0.268, 0.15, 0.55, 0.83))
    ax.set_xlim(*XLIM)
    bottom, top = MEAN_ROW + 0.6, -1.35         # the first dataset at the top, below the two directions
    ax.set_ylim(bottom, top)
    ax.vlines((-5, 5, 10), bottom, -0.5, color="0.88", lw=0.6, zorder=0)
    ax.axvline(0, color="0.15", lw=0.8, zorder=4)
    for i, r in enumerate(t.to_dict("records")):
        mean, x = r["dataset"] == "Mean", r["points"]
        y = MEAN_ROW if mean else i
        colour, edge = (FRAME, EDGE) if mean else (AHEAD, AHEAD) if x > 0 else (BEHIND, EDGE)
        ax.barh(y, x, height=BAR, color=colour if mean or r["marker"] else tint(colour, 0.80), edgecolor=edge,
                lw=0.5, zorder=2)
        if not mean:                            # white casing, so that the line also shows on a dark bar
            for shade, width in (("white", 2.0), ("0.1", 0.8)):
                ax.plot([x - r["sd"], x + r["sd"]], [y, y], color=shade, lw=width, zorder=3, solid_capstyle="butt")
        text = dict(va="center", transform=ax.get_yaxis_transform(), clip_on=False)
        ax.text(-0.03, y, r["dataset"], ha="right", fontsize=7, **text)
        ax.text(1.2, y, signed(x), ha="right", fontsize=7, **text)
        ax.text(1.21, y, r["marker"], ha="left", fontsize=5.5, **text)
    ax.plot([-0.47, 1.31], [8.72, 8.72], color="0.6", lw=0.5, transform=ax.get_yaxis_transform(), clip_on=False)
    ax.text(-0.35, -0.95, "\u2190 favours AGLMF", ha="right", va="center", fontsize=6.5)
    ax.text(0.35, -0.95, "favours AGLMFW \u2192", ha="left", va="center", fontsize=6.5)
    ax.set_xticks([-5, 0, 5, 10], ["\u22125", "0", "+5", "+10"])
    ax.set_yticks([])
    ax.tick_params(labelsize=7, length=2.5)
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.set_xlabel("accuracy difference (points)", fontsize=8)
    ax.text(-0.435, (len(DATASETS) - 1) / 2, "dataset", rotation=90, ha="center", va="center", fontsize=8,
            transform=ax.get_yaxis_transform(), clip_on=False)      # the vertical axis, centred on the datasets
    fig.savefig(path, metadata=PDF_META)
    plt.close(fig)
    print("wrote", path)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    parts = {c: differences(c) for c in PANELS}
    for c, t in parts.items():
        draw(t, OUT / f"accuracy_difference_{c}.pdf")
    pd.concat(parts.values()).to_csv(OUT / "accuracy_difference.csv", index=False, float_format="%.6f")
    print("wrote", OUT / "accuracy_difference.csv")


if __name__ == "__main__":
    main()
