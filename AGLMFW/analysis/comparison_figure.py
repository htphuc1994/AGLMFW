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
XLIM = (-11.7, 16.6)                            # points; the same in both panels, with room for the values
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
    """One panel, with one vertical axis: the datasets on the left. Each value stands at the outer end of
    its bar or line; in a column of their own the values would look like a second vertical axis."""
    fig = plt.figure(figsize=(2.45, 2.35))
    ax = fig.add_axes((0.272, 0.15, 0.718, 0.83))
    ax.set_xlim(*XLIM)
    bottom, top, first = MEAN_ROW + 0.6, -1.35, -0.6    # rows run downwards, below the line with the two directions
    ax.set_ylim(bottom, top)
    ax.vlines((-10, -5, 5, 10, 15), bottom, first, color="0.9", lw=0.6, zorder=0)
    ax.vlines(0, bottom, top, color="0.55", lw=0.6, zorder=1)
    rows = [MEAN_ROW if name == "Mean" else i for i, name in enumerate(t["dataset"])]
    for y, r in zip(rows, t.to_dict("records")):
        mean, x = r["dataset"] == "Mean", r["points"]
        colour, edge = (FRAME, EDGE) if mean else (AHEAD, AHEAD) if x > 0 else (BEHIND, EDGE)
        ax.barh(y, x, height=BAR, color=colour if mean or r["marker"] else tint(colour, 0.80), edgecolor=edge,
                lw=0.5, zorder=2)
        if not mean:                            # white casing, so that the line also shows on a dark bar
            for shade, width in (("white", 2.0), ("0.1", 0.8)):
                ax.plot([x - r["sd"], x + r["sd"]], [y, y], color=shade, lw=width, zorder=3, solid_capstyle="butt")
        side = 1 if x > 0 else -1
        end = x + side * (0 if mean else r["sd"])
        parts = [(signed(x), 7)] + ([(r["marker"], 5.5)] if r["marker"] else [])    # text and size, left to right
        at, coords, gap = (end, y), "data", 2.4
        for s, size in parts[::side]:           # outwards from the bar: each text starts where the last one ended
            coords = ax.annotate(s, at, xycoords=coords, xytext=(gap * side, 0), textcoords="offset points",
                                 ha="left" if side > 0 else "right", va="center", fontsize=size, zorder=1.5,
                                 bbox=dict(fc="white", ec="none", pad=0.4))
            at, gap = ((1 if side > 0 else 0), 0.5), 1.4
    ax.plot([-0.375, 1.0], [8.72, 8.72], color="0.6", lw=0.5, transform=ax.get_yaxis_transform(), clip_on=False)
    ax.text(-0.5, -0.95, "\u2190 favours AGLMF", ha="right", va="center", fontsize=6.5)
    ax.text(0.5, -0.95, "favours AGLMFW \u2192", ha="left", va="center", fontsize=6.5)
    ax.set_xticks([-10, -5, 0, 5, 10, 15], ["\u221210", "\u22125", "0", "+5", "+10", "+15"])
    ax.set_yticks(rows, t["dataset"])
    ax.tick_params(labelsize=7, length=2.5, pad=2)
    ax.spines[["right", "top"]].set_visible(False)
    ax.spines["left"].set_bounds(bottom, first)
    ax.set_xlabel("accuracy difference (points)", fontsize=8)
    ax.set_ylabel("dataset", fontsize=8)
    middle = (bottom - (len(DATASETS) - 1) / 2) / (bottom - top)
    ax.yaxis.set_label_coords(-0.305, middle)   # centred on the datasets, not on the mean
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
