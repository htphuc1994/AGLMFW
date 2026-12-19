"""Overview figure of the manuscript (Fig. 1): the AGLMFW method, with its five contributions marked.

Inside the dashed frame is one run for one weighting rule and one value of lambda: views, per-view
graphs fitted to row-normalised targets (contribution 1), view losses scaled by the graph energies
(contribution 1), weights from the regularised problem (contribution 2), the consensus embedding
and the labels; the four updates repeat while the objective never rises (contribution 3). The
label-free configuration repeats the run over the rules, values of lambda and seeds and keeps the
configuration with the smallest normalised cut (contribution 4); the results give the practical
guidance (contribution 5). Small bars in the losses and weights boxes sketch one loss and one weight
per view; the hatched view, loss and weight belong to a view of pure noise, which has a large loss
and gets a small weight. The figure holds no data.

Drawn at its printed size (the 5-inch text width), so the lettering prints at 7 to 7.5 pt, with
black text on white and the accent colour of the other figures (matplotlib's "hot" map). Every box
is sized from its measured text.

Usage (from the AGLMFW folder):  python3 analysis/overview_figure.py
Output: results_rev1/analysis/overview/overview.pdf (copied into the manuscript by make_tables.py)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results_rev1" / "analysis" / "overview"
ACCENT = matplotlib.colormaps["hot"](0.18)      # the dark red of the entropy rule in the other figures
EDGE, INK, SUB = "0.35", "0.0", "0.25"          # outlines, titles, secondary text
TITLE, TEXT = 7.5, 7.0                          # points, at the printed size
ROUND = "round,pad=0,rounding_size=9"
W, H = 1000, 520                                # drawing units; 1 unit = 0.005 inch
PAD, LINE, GAP = 13, 23, 30                     # inner margin, line pitch, gap between boxes


class Sketch:
    def __init__(self):
        self.fig = plt.figure(figsize=(W / 200, H / 200))
        self.ax = self.fig.add_axes((0, 0, 1, 1))
        self.ax.set_xlim(0, W)
        self.ax.set_ylim(0, H)
        self.ax.axis("off")
        self.renderer = FigureCanvasAgg(self.fig).get_renderer()

    def width(self, s, size, bold=False) -> float:
        """Width of a text in drawing units."""
        t = self.ax.text(0, 0, s, fontsize=size, fontweight="bold" if bold else "normal")
        bb = t.get_window_extent(renderer=self.renderer)
        t.remove()
        return bb.width * W / self.fig.bbox.width

    def box_width(self, title, lines) -> float:
        return max([self.width(title, TITLE, True)] + [self.width(s, TEXT) for s in lines]) + 2 * PAD

    def box(self, x, y, w, h, title, lines=(), fill="0.97"):
        ax = self.ax
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=ROUND, fc=fill, ec=EDGE, lw=0.7))
        top = y + h - 20
        ax.text(x + w / 2, top, title, ha="center", va="center", fontsize=TITLE, fontweight="bold", color=INK)
        for i, s in enumerate(lines):
            ax.text(x + w / 2, top - 26 - LINE * i, s, ha="center", va="center", fontsize=TEXT, color=SUB)

    def arrow(self, pts, color: object = "0.2", lw=0.8):
        """Straight segments through pts, with an arrowhead on the last one."""
        for a, b in zip(pts[:-2], pts[1:-1]):
            self.ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, solid_capstyle="butt")
        self.ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=7, lw=lw,
                                          color=color, shrinkA=0, shrinkB=0))

    def bars(self, cx, base, heights, fill):
        """Four small bars centred at cx, one per view; the last, hatched, is the pure-noise view.
        They sketch the idea (the noise view has a large loss and gets a small weight); they are not data."""
        bw, bg = 13, 6
        left = cx - (len(heights) * bw + (len(heights) - 1) * bg) / 2
        for i, hb in enumerate(heights):
            noise = i == len(heights) - 1
            self.ax.add_patch(Rectangle((left + i * (bw + bg), base), bw, hb, fc="white" if noise else fill,
                                        ec="0.4" if noise else "none", lw=0.5, hatch="//////" if noise else None))

    def marker(self, x, y, n):
        self.ax.add_patch(Circle((x, y), 12, fc="white", ec=ACCENT, lw=1.3, zorder=5))
        self.ax.text(x, y - 0.5, str(n), ha="center", va="center", fontsize=TEXT, fontweight="bold",
                     color=INK, zorder=6)


def main() -> None:
    k = Sketch()
    ax = k.ax

    # one run, left to right; the boxes are as wide as their text
    row = [("Views", []),
           ("Graphs $M^{(v)}$", ["fitted to $A^{(v)}$,", "rows sum to 1"]),
           ("View losses", [r"$\ell_v=\mathcal{L}^{(v)}/\,(c_v\, s)$"]),
           (r"Weights $\alpha$", [r"$\min\ \Sigma_v\, \alpha^{(v)}\ell_v+\gamma R(\alpha)$"]),
           ("Consensus $H$", ["view $v$ counts", r"$\propto \alpha^{(v)}/\,c_v$"])]
    widths = [max(k.box_width(t, ls), 74) for t, ls in row]
    x0 = (W - sum(widths) - GAP * (len(row) - 1)) / 2
    xs = [x0 + sum(widths[:i]) + GAP * i for i in range(len(row))]
    y, h = 290, 100

    # the dashed frame: the run that the label-free configuration repeats (contribution 4)
    ax.add_patch(FancyBboxPatch((6, 112), W - 12, H - 118, boxstyle="round,pad=0,rounding_size=14",
                                fc="none", ec="0.45", lw=0.8, ls=(0, (4, 3))))

    for (title, lines), x, w in zip(row, xs, widths):
        if title == "Views":
            ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=ROUND, fc="0.97", ec=EDGE, lw=0.7))
            ax.text(x + w / 2, y + h - 20, title, ha="center", va="center", fontsize=TITLE,
                    fontweight="bold", color=INK)
            for i in range(4):                  # three views and a hatched pure-noise view
                noise = i == 3
                ax.add_patch(Rectangle((x + 12, y + 54 - 13 * i), w - 24, 9, fc="white" if noise else "0.72",
                                       ec="0.4" if noise else "none", lw=0.5,
                                       hatch="//////" if noise else None))
        else:
            k.box(x, y, w, h, title, lines)
    # small bars per view, as in the Views box: losses (the noise view's is largest) and weights
    # (the noise view's is smallest)
    k.bars(xs[2] + widths[2] / 2, y + 11, [10, 12, 14, 27], "0.72")
    k.bars(xs[3] + widths[3] / 2, y + 11, [29, 22, 17, 4], "0.42")
    for i in range(len(row) - 1):
        k.arrow([(xs[i] + widths[i], y + h / 2), (xs[i + 1], y + h / 2)])

    # labels below the consensus
    cx = xs[-1] + widths[-1] / 2
    lw_ = k.box_width("Labels", ["argmax of rows"])
    k.box(cx - lw_ / 2, 184, lw_, 70, "Labels", ["argmax of rows"])
    k.arrow([(cx, y), (cx, 254)])

    # the loop of the four updates (contribution 3)
    gx = xs[1] + widths[1] / 2
    k.arrow([(cx, y + h), (cx, 438), (gx, 438), (gx, y + h)], color=ACCENT, lw=1.0)
    label = "repeat the four updates: $J$ never rises"
    lx = (gx + cx) / 2
    ax.text(lx, 466, label, ha="center", va="center", fontsize=TEXT, color=INK)
    m3 = lx - k.width(label, TEXT) / 2 - 22

    # the label-free configuration (contribution 4): 13 rules x 5 values of lambda, one kept
    gx0, gy0, s, g = 22, 128, 7, 2
    for i in range(13):
        for j in range(5):
            ax.add_patch(Rectangle((gx0 + i * (s + g), gy0 + j * (s + g)), s, s,
                                   fc=ACCENT if (i, j) == (3, 3) else "0.78", ec="none"))
    tx = gx0 + 13 * (s + g) + 44
    ax.text(tx, 172, r"label-free configuration: 13 rules $\times$ 5 values of $\lambda$,",
            ha="left", va="center", fontsize=TEXT, color=INK)
    ax.text(tx, 148, "10 seeds each; keep the smallest normalised cut", ha="left", va="center",
            fontsize=TEXT, color=SUB)

    # practical guidance from the results (contribution 5), below the frame
    gl = "practical guidance: sharpness matters, not the regulariser; the temperature is easy to set"
    gw = k.width(gl, TEXT) + 2 * PAD
    k.ax.add_patch(FancyBboxPatch(((W - gw) / 2, 14), gw, 54, boxstyle=ROUND, fc="white", ec=EDGE, lw=0.7))
    ax.text(W / 2, 41, gl, ha="center", va="center", fontsize=TEXT, color=INK)
    k.arrow([(W / 2, 112), (W / 2, 68)])

    for (mx, my), n in [((xs[1], y + h), 1), ((xs[2], y + h), 1), ((xs[3], y + h), 2), ((m3, 466), 3),
                        ((tx - 22, 160), 4), (((W - gw) / 2, 68), 5)]:
        k.marker(mx, my, n)

    OUT.mkdir(parents=True, exist_ok=True)
    k.fig.savefig(OUT / "overview.pdf")
    plt.close(k.fig)
    print("wrote", OUT / "overview.pdf")


if __name__ == "__main__":
    main()
