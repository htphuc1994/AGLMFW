"""Fig. 2 of the manuscript: spectral clustering in two steps (Section 2.2).

Samples, their nearest-neighbour graph W, its normalisation S = D^-1/2 W D^-1/2 (which keeps the
zero pattern of W), the spectral embedding F (the eigenvectors of the k largest eigenvalues of S),
k-means or spectral rotation, and the labels, one row per sample throughout. Three
groups of samples are drawn throughout, with three markers and the views' dark red, red and orange
from matplotlib's "hot" map; the graphs W and S shade their edges with the same map, light for weak
edges and dark for strong ones, and white where there is no edge. The glyphs sketch the
ideas; the figure holds no data. AGLMF (Fig. 3) is drawn by overview_figure.py, in the layout of
the overview figure (Fig. 4).

Drawn at its printed size (the 5-inch text width) in the style of the overview figure, whose
constants and helpers it reuses: lettering at 7 to 7.5 pt, black text.

Usage (from the AGLMFW folder):  python3 analysis/spectral_figure.py
Output: results_rev1/analysis/spectral/spectral_pipeline.pdf (copied into the manuscript by
make_tables.py)
"""
from pathlib import Path

# the overview figure sets the Agg backend and TrueType fonts before pyplot is imported
from overview_figure import EDGE, FILL, FRAME, HOT, INK, PDF_META, SUB, TEXT, TITLE, VIEW, W, Sketch
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results_rev1" / "analysis" / "spectral"
X = (80, 248, 416, 584, 752, 920)               # centres of the six stages (drawing units, as W)
SLOT = 160                                      # widest text a stage may carry
GROUP = VIEW                                    # three groups in the views' dark red, red and orange (Figs. 1, 3, 4)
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

    def dots(self, cx, cy, rings=False):
        for dx, dy, g in DOTS:
            self.marker(cx + dx, cy + dy, g, 5.2)
        if rings:
            for ox, oy in [(-25, 13), (21, 12), (-6, -28)]:
                self.ax.add_patch(Circle((cx + ox, cy + oy), 19, fc="none", ec=FRAME, lw=0.7, ls=(0, (3, 2))))

    def heat(self, x0, y0, cell=10, jitter=0, faint=0.14):
        """A 9 x 9 graph with three diagonal 3 x 3 blocks (zero diagonal) and a few weak links between them.

        The weak links are symmetric and do not depend on the jitter, so W and S share their zero
        pattern, as D^-1/2 W D^-1/2 does; the jitter and the faint level only change the shades."""
        for i in range(9):
            for j in range(9):
                if i == j:
                    continue
                same = i // 3 == j // 3
                a = 0.85 - 0.25 * ((i + j + jitter) % 3 == 0) if same else (faint if (5 * min(i, j) + 3 * max(i, j)) % 7 == 0 else 0)
                if a:
                    self.ax.add_patch(Rectangle((x0 + j * cell, y0 + (8 - i) * cell), cell - 1.2, cell - 1.2,
                                                fc=HOT(0.95 - 0.8 * a), ec="none", zorder=0.5))
        self.ax.add_patch(Rectangle((x0 - 1, y0 - 1), 9 * cell + 0.8, 9 * cell + 0.8, fc="white", ec=EDGE, lw=0.6,
                                    zorder=0))

    def mat(self, x0, y0, rows=9, cols=3, cw=13, ch=10):
        """An n x k embedding: each row is strongest in the column of its group."""
        for i in range(rows):
            g = i // 3
            for j in range(cols):
                self.ax.add_patch(Rectangle((x0 + j * cw, y0 + (rows - 1 - i) * ch), cw - 1.5, ch - 1.5,
                                            fc=GROUP[g] if j == g else FILL, ec="none"))
        self.ax.add_patch(Rectangle((x0 - 1, y0 - 1), cols * cw + 0.5, rows * ch + 0.5, fc="none", ec=EDGE, lw=0.6))

    def labels(self, x, y0):
        for i in range(9):
            self.ax.add_patch(Rectangle((x - 9, y0 + (8 - i) * 10), 18, 9, fc=GROUP[i // 3], ec="none"))

    def arrows(self, y):
        for a, b in zip(X[:-1], X[1:]):
            self.arrow([(a + 58, y), (b - 58, y)])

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
    k.label(X[1], ty, "graph $W$", ["$K$ nearest", "neighbours"])
    k.label(X[2], ty, "graph $S$", [r"$D^{-1/2}WD^{-1/2}$", "normalised"])
    k.label(X[3], ty, "embedding $F$", ["top-$k$", "eigenvectors"])
    k.label(X[4], ty, "$k$-means", ["or spectral", "rotation"])
    k.label(X[5], ty, "labels")
    k.save("spectral_pipeline.pdf")


if __name__ == "__main__":
    spectral()
