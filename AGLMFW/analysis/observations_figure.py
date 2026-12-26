"""Figure of the three observations of Section 2.1.1 of the manuscript (Fig. 1): how equal or fixed
weights, self-weighted rules and deep or contrastive models set the influence of each view.

Each panel shows three informative views (1 to 3) and a pure-noise view (hatched), as in the
overview figure (Fig. 4). (a) Equal or fixed weights give every view the same share, the noise view
included; any protection must come from other parts of the model. (b) A self-weighted rule gives a
view with a smaller loss a larger weight, so a noise view with a small loss gets the largest weight;
with the loss transcribed from AGLMF, the entropy, quadratic and Hedge rules gave a pure-noise view up
to almost all of the weight on two of the nine data sets (Section 3.1 of the manuscript), whereas
AGLMF's own inverse-residual rule kept it near its uniform share (0.91 of it on average; 1.01 and
1.06 on those two). (c) Deep and contrastive models
train their networks by gradient descent; several report convergence curves, but no proof covers
the whole training. The bars and the curve sketch the ideas; the figure holds no data.

Drawn at its printed size (the 5-inch text width) in the style of the overview figure, whose
constants and helpers it reuses: lettering at 7 to 7.5 pt, black text on white, and the accent
colour of the other figures for the point of each panel.

Usage (from the AGLMFW folder):  python3 analysis/observations_figure.py
Output: results_rev1/analysis/observations/observations.pdf (copied into the manuscript by
make_tables.py)
"""
import math
from pathlib import Path

# the overview figure sets the Agg backend and TrueType fonts before pyplot is imported
from overview_figure import ACCENT, EDGE, INK, PDF_META, ROUND, SUB, TEXT, TITLE, W, Sketch
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results_rev1" / "analysis" / "observations"
H = 390                                         # drawing units, as in the overview (1 unit = 0.005 inch)
PW, X0 = 304, (8, 348, 688)                     # panel width and the left edges of the three panels
COL = (60, 124, 188, 252)                       # centres of the four view columns within a panel
CHIP_Y, LOSS_Y, RULE_Y, WEIGHT_Y, NOTE_Y = 300, 248, 196, 88, 8
UNIT = 160                                      # bar height of a weight of 1 (a weight of 1/4 is 40)


class Panels(Sketch):
    """The overview figure's helpers on a canvas of the same width and of this figure's height."""

    def __init__(self):
        self.fig = plt.figure(figsize=(W / 200, H / 200))
        self.ax = self.fig.add_axes((0, 0, 1, 1))
        self.ax.set_xlim(0, W)
        self.ax.set_ylim(0, H)
        self.ax.axis("off")
        self.renderer = FigureCanvasAgg(self.fig).get_renderer()

    def title(self, x0, s):
        """Panel title, left-aligned, wrapped onto a second line if it is wider than the panel."""
        lines = [""]
        for word in s.split():
            t = (lines[-1] + " " + word).strip()
            if not lines[-1] or self.width(t, TITLE, True) <= PW:
                lines[-1] = t
            else:
                lines.append(word)
        for i, t in enumerate(lines):
            self.ax.text(x0, H - 14 - 23 * i, t, ha="left", va="center", fontsize=TITLE, fontweight="bold",
                         color=INK)

    def views(self, x0):
        """Three informative views, numbered, and the pure-noise view, hatched."""
        for i, dx in enumerate(COL):
            noise = i == 3
            self.ax.add_patch(FancyBboxPatch((x0 + dx - 24, CHIP_Y), 48, 32, boxstyle="round,pad=0,rounding_size=6",
                                             fc="white" if noise else "0.97", ec="0.4" if noise else EDGE, lw=0.7,
                                             hatch="//////" if noise else None))
            if not noise:
                self.ax.text(x0 + dx, CHIP_Y + 16, str(i + 1), ha="center", va="center", fontsize=TEXT, color=INK)

    def bars(self, x0, base, heights, fill, noise_edge):
        """One bar per view on a common baseline; the noise view's is hatched in noise_edge."""
        for i, (dx, h) in enumerate(zip(COL, heights)):
            noise = i == 3
            self.ax.add_patch(Rectangle((x0 + dx - 17, base), 34, h, fc="white" if noise else fill,
                                        ec=noise_edge if noise else "none", lw=0.9 if noise else 0,
                                        hatch="//////" if noise else None))
        self.ax.plot([x0 + 30, x0 + 284], [base, base], color=EDGE, lw=0.6, solid_capstyle="butt")

    def row_label(self, x0, y, s):
        self.ax.text(x0 + 12, y, s, ha="center", va="center", rotation=90, fontsize=TEXT, color=SUB)

    def rule(self, x0, s):
        self.ax.add_patch(FancyBboxPatch((x0 + 30, RULE_Y), 254, 38, boxstyle=ROUND, fc="0.97", ec=EDGE, lw=0.7))
        self.ax.text(x0 + 157, RULE_Y + 19, s, ha="center", va="center", fontsize=TITLE, fontweight="bold",
                     color=INK)

    def note(self, x0, lines):
        self.ax.add_patch(FancyBboxPatch((x0 + 30, NOTE_Y), 254, 52, boxstyle=ROUND, fc="none", ec="0.45", lw=0.7,
                                         ls=(0, (4, 3))))
        for i, s in enumerate(lines):
            self.ax.text(x0 + 157, NOTE_Y + 37 - 22 * i, s, ha="center", va="center", fontsize=TEXT, color=SUB)

    def fits(self, s, size, room, bold=False):
        w = self.width(s, size, bold)
        assert w <= room, f"{s!r} is {w:.0f} units wide, more than {room}"


def main() -> None:
    k = Panels()
    ax = k.ax
    titles = ["(a) Equal or fixed weights", "(b) Self-weighted rules", "(c) Deep and contrastive models"]
    for x0, t in zip(X0, titles):
        k.title(x0, t)
        k.views(x0)

    # (a) every view, the noise view included, keeps the same fixed share
    x0 = X0[0]
    for dx in COL:
        k.arrow([(x0 + dx, CHIP_Y - 2), (x0 + dx, RULE_Y + 40)])
    k.rule(x0, r"weight $1/n_v$ each")
    quarter = UNIT / 4
    for dx in COL:
        k.arrow([(x0 + dx, RULE_Y - 2), (x0 + dx, WEIGHT_Y + quarter + 6)])
    k.bars(x0, WEIGHT_Y, [quarter] * 4, "0.42", ACCENT)
    k.row_label(x0, WEIGHT_Y + 32, "weight")
    k.note(x0, ["protection elsewhere:", "error terms, low rank"])

    # (b) a smaller loss gives a larger weight (for the sketch, the weight is inversely proportional to
    # the loss), so a noise view with a small loss gets the largest weight (the bars are not data)
    x0 = X0[1]
    losses = [34, 30, 38, 13]
    inv = [1 / v for v in losses]
    weights = [UNIT * v / sum(inv) for v in inv]
    k.bars(x0, LOSS_Y, losses, "0.72", "0.4")
    k.row_label(x0, LOSS_Y + 21, "loss")
    k.rule(x0, r"loss $\downarrow$, weight $\uparrow$")
    for dx, wv in zip(COL, weights):
        k.arrow([(x0 + dx, RULE_Y - 2), (x0 + dx, WEIGHT_Y + wv + 6)])
    k.bars(x0, WEIGHT_Y, weights, "0.42", ACCENT)
    k.row_label(x0, WEIGHT_Y + 32, "weight")
    k.note(x0, ["not tested against", "an added noise view"])

    # (c) a network trained by gradient descent; its training loss falls with wiggles, and curves
    # like it are reported without a proof that the whole training converges
    x0 = X0[2]
    l1 = [(x0 + dx, 276) for dx in COL]
    l2 = [(x0 + dx, 244) for dx in (92, 156, 220)]
    l3 = [(x0 + dx, 212) for dx in (124, 188)]
    out = (x0 + 156, 182)
    for a, b in [(p, q) for p in l1 for q in l2] + [(p, q) for p in l2 for q in l3] + [(p, out) for p in l3]:
        ax.plot([a[0], b[0]], [a[1], b[1]], color="0.6", lw=0.5, zorder=1)
    for dx in COL:
        ax.plot([x0 + dx, x0 + dx], [CHIP_Y, 283], color="0.6", lw=0.5, zorder=1)
    for p in l1 + l2 + l3:
        ax.add_patch(Circle(p, 7, fc="white", ec=EDGE, lw=0.7, zorder=2))
    ax.add_patch(Circle(out, 9, fc=ACCENT, ec="none", zorder=2))
    ax.text(out[0] + 16, out[1], "clusters", ha="left", va="center", fontsize=TEXT, fontweight="bold",
            color=ACCENT)
    k.fits("trained by gradient descent", TEXT, PW - 20)
    ax.text(x0 + 157, 158, "trained by gradient descent", ha="center", va="center", fontsize=TEXT, color=SUB)
    ax.plot([x0 + 30, x0 + 30, x0 + 284], [136, 12, 12], color=EDGE, lw=0.6, solid_capstyle="butt")
    xs, ys = [], []
    for i in range(121):
        t = i / 120
        xs.append(x0 + 36 + 244 * t)
        ys.append(26 + 66 * math.exp(-2.6 * t) + 6 * math.sin(22 * t) * math.exp(-0.9 * t))
    assert max(ys) < 98, "the curve must stay below the two lines of text above it"
    ax.plot(xs, ys, color="0.2", lw=1.0)
    ax.text(x0 + 40, 24, "training loss", ha="left", va="center", fontsize=TEXT, color=SUB)
    ax.text(x0 + 280, 126, "curves reported,", ha="right", va="center", fontsize=TEXT, fontweight="bold",
            color=ACCENT)
    ax.text(x0 + 280, 106, "no convergence proof", ha="right", va="center", fontsize=TEXT, fontweight="bold",
            color=ACCENT)

    # every line of text must fit its box or its panel
    for s in [r"weight $1/n_v$ each", r"loss $\downarrow$, weight $\uparrow$"]:
        k.fits(s, TITLE, 254 - 26, bold=True)
    for s in ["protection elsewhere:", "error terms, low rank", "not tested against", "an added noise view"]:
        k.fits(s, TEXT, 254 - 26)
    k.fits("no convergence proof", TEXT, 244, bold=True)

    OUT.mkdir(parents=True, exist_ok=True)
    k.fig.savefig(OUT / "observations.pdf", metadata=PDF_META)
    plt.close(k.fig)
    print("wrote", OUT / "observations.pdf")


if __name__ == "__main__":
    main()
