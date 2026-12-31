"""Figure of the three observations of Section 2.1.1 of the manuscript (Fig. 1): how equal or fixed
weights, self-weighted rules and deep or contrastive models set the influence of each view.

Each panel shows three informative views (1 to 3) and a pure-noise view (hatched), as in the
overview figure (Fig. 4). (a) Equal or fixed weights give every view the same share, the noise view
included; any protection must come from other parts of the model. (b) A self-weighted rule gives a
view with a smaller loss a larger weight, so a noise view with a small loss gets the largest weight;
with the loss transcribed from AGLMF, the entropy, quadratic and Hedge rules gave a pure-noise view up
to almost all of the weight on two of the nine datasets (Section 3.1 of the manuscript), whereas
AGLMF's own inverse-residual rule kept it near its uniform share (0.91 of it on average; 1.01 and
1.06 on those two). (c) Deep and contrastive models
train their networks by gradient descent; several report convergence curves, but no proof covers
the whole training. The bars and the curve sketch the ideas; the figure holds no data.

The three panels are separate files, set side by side in the manuscript with LaTeX sub-captions
(a) to (c), which carry the panel titles. Each is drawn at its printed size (0.32 of the 5-inch
text width) in the style of the overview figure, whose constants and helpers it reuses: lettering
at 7 to 7.5 pt, black text, the views in the dark red, red and orange of the other figures, light
warm box fills, and the accent colour for the point of each panel.

Usage (from the AGLMFW folder):  python3 analysis/observations_figure.py
Output: results_rev1/analysis/observations/observations_a.pdf, observations_b.pdf and
observations_c.pdf (copied into the manuscript by make_tables.py)
"""
import math
from pathlib import Path

# the overview figure sets the Agg backend and TrueType fonts before pyplot is imported
from overview_figure import (ACCENT, EDGE, FILL, FRAME, INK, NOISE_EDGE, PDF_META, ROUND, SUB, TEXT, TITLE,
                             VIEW, Sketch, tint)
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results_rev1" / "analysis" / "observations"
CW, H = 320, 338                                # one panel, in drawing units (1 unit = 0.005 inch): 1.6 in
PW, X0 = 304, 4                                 # panel width and its left edge on the canvas
COL = (60, 124, 188, 252)                       # centres of the four view columns within a panel
CHIP_Y, LOSS_Y, RULE_Y, WEIGHT_Y, NOTE_Y = 300, 262, 196, 88, 5
LOSS_AXIS, WEIGHT_AXIS = 34, 84                 # height of the vertical axes of the losses and the weights
UNIT = 160                                      # bar height of a weight of 1 (a weight of 1/4 is 40)
NET = "#c4b3a9"                                 # the network's connections, light warm grey


class Panel(Sketch):
    """The overview figure's helpers on a canvas of one panel."""

    def __init__(self):
        self.fig = plt.figure(figsize=(CW / 200, H / 200))
        self.ax = self.fig.add_axes((0, 0, 1, 1))
        self.ax.set_xlim(0, CW)
        self.ax.set_ylim(0, H)
        self.ax.axis("off")
        self.renderer = FigureCanvasAgg(self.fig).get_renderer()

    def width(self, s, size, bold=False) -> float:
        """Width of a text in drawing units, on this canvas."""
        t = self.ax.text(0, 0, s, fontsize=size, fontweight="bold" if bold else "normal")
        bb = t.get_window_extent(renderer=self.renderer)
        t.remove()
        return bb.width * CW / self.fig.bbox.width

    def views(self, x0):
        """Three informative views, numbered, in their colours, and the pure-noise view, hatched."""
        for i, dx in enumerate(COL):
            noise = i == 3
            self.ax.add_patch(FancyBboxPatch((x0 + dx - 24, CHIP_Y), 48, 32, boxstyle="round,pad=0,rounding_size=6",
                                             fc="white" if noise else tint(VIEW[i], 0.78),
                                             ec=NOISE_EDGE if noise else VIEW[i], lw=0.8,
                                             hatch="//////" if noise else None))
            if not noise:
                self.ax.text(x0 + dx, CHIP_Y + 16, str(i + 1), ha="center", va="center", fontsize=TEXT, color=INK)

    def bars(self, x0, base, heights, noise_edge, axis, name):
        """One bar per view, in the view's colour, on a horizontal axis named "view" and a vertical one, axis
        units high, called name; the noise view's bar is hatched in noise_edge."""
        for i, (dx, h) in enumerate(zip(COL, heights)):
            noise = i == 3
            self.ax.add_patch(Rectangle((x0 + dx - 17, base), 34, h, fc="white" if noise else VIEW[i],
                                        ec=noise_edge if noise else "none", lw=0.9 if noise else 0,
                                        hatch="//////" if noise else None))
        self.ax.plot([x0 + 30, x0 + 30, x0 + 284], [base + axis, base, base], color=EDGE, lw=0.6,
                     solid_capstyle="butt")
        self.row_label(x0, base + axis / 2, name)
        self.axis_label(x0, base - 14, "view")

    def row_label(self, x0, y, s):
        self.ax.text(x0 + 12, y, s, ha="center", va="center", rotation=90, fontsize=TEXT, color=SUB)

    def axis_label(self, x0, y, s):
        self.ax.text(x0 + 156, y, s, ha="center", va="center", fontsize=TEXT, color=SUB)

    def rule(self, x0, s):
        self.ax.add_patch(FancyBboxPatch((x0 + 30, RULE_Y), 254, 38, boxstyle=ROUND, fc=FILL, ec=EDGE, lw=0.7))
        self.ax.text(x0 + 157, RULE_Y + 19, s, ha="center", va="center", fontsize=TITLE, fontweight="bold",
                     color=INK)

    def note(self, x0, lines):
        self.ax.add_patch(FancyBboxPatch((x0 + 30, NOTE_Y), 254, 52, boxstyle=ROUND, fc="none", ec=FRAME, lw=0.7,
                                         ls=(0, (4, 3))))
        for i, s in enumerate(lines):
            self.ax.text(x0 + 157, NOTE_Y + 37 - 22 * i, s, ha="center", va="center", fontsize=TEXT, color=SUB)

    def fits(self, s, size, room, bold=False):
        w = self.width(s, size, bold)
        assert w <= room, f"{s!r} is {w:.0f} units wide, more than {room}"

    def save(self, name):
        OUT.mkdir(parents=True, exist_ok=True)
        self.fig.savefig(OUT / name, metadata=PDF_META)
        plt.close(self.fig)
        print("wrote", OUT / name)


def equal_weights(k, x0) -> None:
    """(a) every view, the noise view included, keeps the same fixed share."""
    for dx in COL:
        k.arrow([(x0 + dx, CHIP_Y - 2), (x0 + dx, RULE_Y + 40)])
    k.rule(x0, r"weight $1/n_v$ each")
    quarter = UNIT / 4
    for dx in COL:
        k.arrow([(x0 + dx, RULE_Y - 2), (x0 + dx, WEIGHT_Y + quarter + 6)])
    k.bars(x0, WEIGHT_Y, [quarter] * 4, ACCENT, WEIGHT_AXIS, "weight")
    k.note(x0, ["protection elsewhere:", "error terms, low rank"])
    k.fits(r"weight $1/n_v$ each", TITLE, 254 - 26, bold=True)
    for s in ["protection elsewhere:", "error terms, low rank"]:
        k.fits(s, TEXT, 254 - 26)


def self_weighted(k, x0) -> None:
    """(b) a smaller loss gives a larger weight (for the sketch, the weight is inversely proportional to
    the loss), so a noise view with a small loss gets the largest weight (the bars are not data)."""
    losses = [27, 24, 30, 10.4]
    inv = [1 / v for v in losses]
    weights = [UNIT * v / sum(inv) for v in inv]
    k.bars(x0, LOSS_Y, losses, NOISE_EDGE, LOSS_AXIS, "loss")
    k.rule(x0, r"loss $\downarrow$, weight $\uparrow$")
    for dx, wv in zip(COL, weights):
        k.arrow([(x0 + dx, RULE_Y - 2), (x0 + dx, WEIGHT_Y + wv + 6)])
    k.bars(x0, WEIGHT_Y, weights, ACCENT, WEIGHT_AXIS, "weight")
    k.note(x0, ["not tested against", "an added noise view"])
    k.fits(r"loss $\downarrow$, weight $\uparrow$", TITLE, 254 - 26, bold=True)
    for s in ["not tested against", "an added noise view"]:
        k.fits(s, TEXT, 254 - 26)


def deep_models(k, x0) -> None:
    """(c) a network trained by gradient descent; its training loss falls with wiggles, and curves like
    it are reported without a proof that the whole training converges."""
    ax = k.ax
    l1 = [(x0 + dx, 276) for dx in COL]
    l2 = [(x0 + dx, 244) for dx in (92, 156, 220)]
    l3 = [(x0 + dx, 212) for dx in (124, 188)]
    out = (x0 + 156, 182)
    for a, b in [(p, q) for p in l1 for q in l2] + [(p, q) for p in l2 for q in l3] + [(p, out) for p in l3]:
        ax.plot([a[0], b[0]], [a[1], b[1]], color=NET, lw=0.5, zorder=1)
    for dx in COL:
        ax.plot([x0 + dx, x0 + dx], [CHIP_Y, 283], color=NET, lw=0.5, zorder=1)
    for p in l1 + l2 + l3:
        ax.add_patch(Circle(p, 7, fc="white", ec=EDGE, lw=0.7, zorder=2))
    ax.add_patch(Circle(out, 9, fc=ACCENT, ec="none", zorder=2))
    ax.text(out[0] + 16, out[1], "clusters", ha="left", va="center", fontsize=TEXT, fontweight="bold",
            color=ACCENT)
    k.fits("trained by gradient descent", TEXT, PW - 20)
    ax.text(x0 + 157, 158, "trained by gradient descent", ha="center", va="center", fontsize=TEXT, color=SUB)
    ax.plot([x0 + 30, x0 + 30, x0 + 284], [136, 28, 28], color=EDGE, lw=0.6, solid_capstyle="butt")
    xs, ys = [], []
    for i in range(121):
        t = i / 120
        xs.append(x0 + 36 + 244 * t)
        ys.append(36 + 56 * math.exp(-2.6 * t) + 5 * math.sin(22 * t) * math.exp(-0.9 * t))
    assert max(ys) < 98, "the curve must stay below the two lines of text above it"
    ax.plot(xs, ys, color=VIEW[1], lw=1.1)
    k.row_label(x0, 82, "training loss")
    k.axis_label(x0, 14, "epoch")
    ax.text(x0 + 280, 126, "curves reported,", ha="right", va="center", fontsize=TEXT, fontweight="bold",
            color=ACCENT)
    ax.text(x0 + 280, 106, "no convergence proof", ha="right", va="center", fontsize=TEXT, fontweight="bold",
            color=ACCENT)
    k.fits("no convergence proof", TEXT, 244, bold=True)


def main() -> None:
    # one file per panel; the manuscript sets the panel titles as sub-captions (a) to (c)
    for name, draw in [("observations_a.pdf", equal_weights), ("observations_b.pdf", self_weighted),
                       ("observations_c.pdf", deep_models)]:
        k = Panel()
        k.views(X0)
        draw(k, X0)
        k.save(name)


if __name__ == "__main__":
    main()
