"""Figures of the two pipelines of the manuscript: spectral clustering in two steps (Fig. 2,
Section 2.2) and AGLMF in one step (Fig. 3, Section 2.3).

Fig. 2: samples, their nearest-neighbour graph W, its normalisation S = D^-1/2 W D^-1/2, the
spectral embedding F of the k largest eigenvectors, k-means or spectral rotation, and the labels.
Fig. 3: several views, one input graph S^(v) per view, learned graphs M^(v) whose rows sum to one,
each factorised as H F^(v)T with a non-negative consensus H shared by all views, and the labels
read as the arg max of each row of H; the updates of H, F^(v) and M^(v) alternate. Three groups of
samples are drawn throughout, with three markers and three greys. The glyphs sketch the ideas; the
figures hold no data.

Drawn at their printed size (the 5-inch text width) in the style of the overview figure, whose
constants and helpers they reuse: lettering at 7 to 7.5 pt, black text on white, and the accent
colour of the other figures for the alternating updates.

Usage (from the AGLMFW folder):  python3 analysis/pipelines_figure.py
Output: results_rev1/analysis/pipelines/spectral_pipeline.pdf and aglmf_pipeline.pdf (copied into
the manuscript by make_tables.py)
"""
from pathlib import Path

# the overview figure sets the Agg backend and TrueType fonts before pyplot is imported
from overview_figure import ACCENT, EDGE, INK, PDF_META, SUB, TEXT, TITLE, W, Sketch
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results_rev1" / "analysis" / "pipelines"
X = (80, 248, 416, 584, 752, 920)               # centres of the six stages (drawing units, as W)
SLOT = 160                                      # widest text a stage may carry
GROUP = ("0.12", "0.45", "0.72")                # three groups, three greys that also print in black and white
DOTS = [(-26, 14, 0), (-16, 24, 0), (-32, 2, 0), (18, 20, 1), (30, 10, 1), (14, 6, 1),
        (-8, -22, 2), (6, -30, 2), (-16, -32, 2)]


class Panels(Sketch):
    """The overview figure's helpers on a canvas of the same width and of a given height."""

    def __init__(self, height):
        self.H = height
        self.fig = plt.figure(figsize=(W / 200, height / 200))
        self.ax = self.fig.add_axes((0, 0, 1, 1))
        self.ax.set_xlim(0, W)
        self.ax.set_ylim(0, height)
        self.ax.axis("off")
        self.renderer = FigureCanvasAgg(self.fig).get_renderer()

    def fits(self, s, size, bold=False):
        w = self.width(s, size, bold)
        assert w <= SLOT, f"{s!r} is {w:.0f} units wide, more than {SLOT}"

    def label(self, x, y, title, subs=()):
        self.fits(title, TITLE, True)
        self.ax.text(x, y, title, ha="center", va="center", fontsize=TITLE, fontweight="bold", color=INK)
        for i, s in enumerate(subs):
            self.fits(s, TEXT)
            self.ax.text(x, y - 25 - 18 * i, s, ha="center", va="center", fontsize=TEXT, color=SUB)

    def marker(self, x, y, g, r=5.5):
        ax = self.ax
        if g == 0:
            ax.add_patch(Circle((x, y), r, fc=GROUP[0], ec="white", lw=0.6, zorder=3))
        elif g == 1:
            ax.add_patch(Rectangle((x - r, y - r), 2 * r, 2 * r, fc=GROUP[1], ec="white", lw=0.6, zorder=3))
        else:
            ax.fill([x, x + r + 1, x - r - 1], [y + r + 1, y - r, y - r], fc=GROUP[2], ec="white", lw=0.6, zorder=3)

    def dots(self, cx, cy, rings=False, scale=1.0):
        for dx, dy, g in DOTS:
            self.marker(cx + dx * scale, cy + dy * scale, g, 5.2 * scale)
        if rings:
            for ox, oy in [(-25, 13), (21, 12), (-6, -28)]:
                self.ax.add_patch(Circle((cx + ox, cy + oy), 19, fc="none", ec="0.35", lw=0.7, ls=(0, (3, 2))))

    def heat(self, x0, y0, cell=10, jitter=0, faint=0.14, z=0.0):
        """A 9 x 9 graph with three diagonal 3 x 3 blocks (zero diagonal) and a few weak links between them.
        z orders stacked graphs: a later graph's white ground covers the ones behind it."""
        for i in range(9):
            for j in range(9):
                if i == j:
                    continue
                same = i // 3 == j // 3
                a = 0.85 - 0.25 * ((i + j + jitter) % 3 == 0) if same else (faint if (i * 5 + j * 3 + jitter) % 7 == 0 else 0)
                if a:
                    self.ax.add_patch(Rectangle((x0 + j * cell, y0 + (8 - i) * cell), cell - 1.2, cell - 1.2,
                                                fc="0.25", alpha=a, ec="none", zorder=z + 0.5))
        self.ax.add_patch(Rectangle((x0 - 1, y0 - 1), 9 * cell + 0.8, 9 * cell + 0.8, fc="white", ec=EDGE, lw=0.6,
                                    zorder=z))

    def mat(self, x0, y0, rows=6, cols=3, cw=13, ch=15, outline=False):
        """An n x k embedding: each row is strongest in the column of its group."""
        for i in range(rows):
            g = i // 2
            for j in range(cols):
                hit = j == g
                self.ax.add_patch(Rectangle((x0 + j * cw, y0 + (rows - 1 - i) * ch), cw - 1.5, ch - 1.5,
                                            fc=GROUP[g] if hit else "0.93", ec="none"))
                if outline and hit:
                    self.ax.add_patch(Rectangle((x0 + j * cw - 0.8, y0 + (rows - 1 - i) * ch - 0.8), cw, ch, fc="none",
                                                ec=INK, lw=1.0))
        self.ax.add_patch(Rectangle((x0 - 1, y0 - 1), cols * cw + 0.5, rows * ch + 0.5, fc="none", ec=EDGE, lw=0.6))

    def labels(self, x, y0):
        for i in range(6):
            self.ax.add_patch(Rectangle((x - 9, y0 + (5 - i) * 15), 18, 13.5, fc=GROUP[i // 2], ec="none"))

    def arrows(self, y, skip=()):
        for k, (a, b) in enumerate(zip(X[:-1], X[1:])):
            self.arrow([(a + (68 if k in skip else 58), y), (b - (66 if k + 1 in skip else 58), y)])

    def save(self, name):
        OUT.mkdir(parents=True, exist_ok=True)
        self.fig.savefig(OUT / name, metadata=PDF_META)
        plt.close(self.fig)
        print("wrote", OUT / name)


def spectral() -> None:
    k = Panels(195)
    gy = 135
    k.dots(X[0], gy)
    k.heat(X[1] - 45, gy - 45)
    k.heat(X[2] - 45, gy - 45, jitter=1, faint=0.2)
    k.mat(X[3] - 20, gy - 45)
    k.dots(X[4], gy, rings=True)
    k.labels(X[5], gy - 45)
    k.arrows(gy)
    ty = gy - 68
    k.label(X[0], ty, "samples")
    k.label(X[1], ty, "graph W", ["K nearest", "neighbours"])
    k.label(X[2], ty, "graph S", [r"$D^{-1/2}WD^{-1/2}$", "normalised"])
    k.label(X[3], ty, "embedding F", ["k largest", "eigenvectors"])
    k.label(X[4], ty, "k-means", ["or spectral", "rotation"])
    k.label(X[5], ty, "labels")
    k.save("spectral_pipeline.pdf")


def aglmf() -> None:
    k = Panels(262)
    gy = 150
    ax = k.ax
    for o in (8, 0, -8):                        # views 1 to n_v, the front one with its samples
        ax.add_patch(FancyBboxPatch((X[0] - 40 - o, gy - 40 + o), 80, 80, boxstyle="round,pad=0,rounding_size=8",
                                    fc="white", ec=EDGE, lw=0.6))
    k.dots(X[0] + 8, gy - 8, scale=0.8)
    for z, (o, jit) in enumerate(((6, 2), (0, 1), (-6, 0))):
        k.heat(X[1] - 40 - o, gy - 40 + o, cell=9, jitter=jit, z=1 + z)
    for z, (o, jit) in enumerate(((6, 1), (0, 2), (-6, 0))):
        k.heat(X[2] - 40 - o, gy - 40 + o, cell=9, jitter=jit, faint=0.08, z=1 + z)
    k.mat(X[3] - 62, gy - 45, cw=10, ch=15)    # H (n x k) times F^(v)T (k x n)
    ax.text(X[3] - 21, gy, r"$\times$", ha="center", va="center", fontsize=TITLE, color=INK)
    for j in range(6):
        g = j // 2
        for i in range(3):
            ax.add_patch(Rectangle((X[3] - 12 + j * 12, gy + 16 - (i + 1) * 12), 10.5, 10.5,
                                   fc=GROUP[g] if i == g else "0.93", ec="none"))
    ax.add_patch(Rectangle((X[3] - 13, gy - 21), 73, 37, fc="none", ec=EDGE, lw=0.6))
    k.mat(X[4] - 20, gy - 45, outline=True)
    k.labels(X[5], gy - 45)
    k.arrows(gy, skip=(3,))
    ty = gy - 74
    k.label(X[0], ty, "views", [r"1 to $n_v$"])
    k.label(X[1], ty, r"$S^{(v)}$", ["input graph,", "one per view"])
    k.label(X[2], ty, r"$M^{(v)}$", ["learned graph,", "rows sum to 1"])
    k.label(X[3], ty, r"$M^{(v)}\approx HF^{(v)\top}$", ["H shared", "by all views"])
    k.label(X[4], ty, r"$H\geq 0$", ["consensus,", r"$n\times k$"])
    k.label(X[5], ty, "labels", ["arg max", "of each row"])
    # the updates of H, F^(v) and M^(v) alternate: a loop from H back to the graphs
    top = gy + 58
    k.arrow([(X[4], gy + 50), (X[4], top + 22), (X[2], top + 22), (X[2], gy + 56)], color=ACCENT, lw=1.0)
    loop = r"alternate the updates of $H$, $F^{(v)}$ and $M^{(v)}$"
    ax.text((X[2] + X[4]) / 2, top + 36, loop, ha="center", va="center", fontsize=TEXT, color=ACCENT)
    k.save("aglmf_pipeline.pdf")


if __name__ == "__main__":
    spectral()
    aglmf()
