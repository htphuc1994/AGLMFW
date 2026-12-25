"""Figs. 3 and 4 of the manuscript: AGLMF, and the AGLMFW method with its five contributions marked,
drawn in one layout so that a reader can compare them box by box.

Fig. 4. Inside the dashed frame is one run of Algorithm 3.1, for one weighting rule, one value of lambda and
one seed: views, per-view graphs fitted to row-normalised targets (contribution 1), view losses
scaled by the graph energies (contribution 1), weights from the regularised problem
(contribution 2), the consensus embedding and the labels. The loop returns through the update of
the embeddings F_v (orthogonal Procrustes), so it passes the four updates of Algorithm 3.1 in their
order (graphs, weights, consensus, embeddings); its label states the descent guarantee with its
scope, the regularised rules and uniform weights (contribution 3). Below the frame, the label-free
configuration of Algorithm 3.2 repeats the run over the rules, values of lambda and seeds and keeps
the configuration with the smallest Ncut (contribution 4); the results give the
practical guidance (contribution 5). Small bars in the losses and weights boxes sketch one loss and
one weight per view; the hatched view, loss and weight belong to a view of pure noise, which has a
large loss and gets a small weight. The figure holds no data.

Fig. 3 draws AGLMF (Section 2.3) in the same boxes, at the same places, and stops at the dashed
frame, since AGLMF has no label-free configuration: graphs fitted to S_v, the factorisation
residuals r_v, the inverse-residual weights w_v, the consensus, the labels and the loop through
the embeddings. Hollow grey markers (1) to (3) stand where Fig. 4 has its red ones, at the parts
that AGLMFW changes. Its bars sketch residuals that are about equal, so the noise view keeps about
its share of the weight (0.91 times in Table 10). This figure holds no data either.

Drawn at the printed size (the 5-inch text width), so the lettering prints at 7 to 7.5 pt, with
black text on white and the accent colour of the other figures (matplotlib's "hot" map). Every box
is as wide as the wider of its two texts, AGLMF's and AGLMFW's, measured.

Usage (from the AGLMFW folder):  python3 analysis/overview_figure.py
Output: results_rev1/analysis/overview/overview.pdf (Fig. 4) and aglmf_overview.pdf (Fig. 3),
copied into the manuscript by make_tables.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42   # embed TrueType fonts, not Type 3, in the PDFs
# No creation date in the PDFs: it carries the local time zone into the blind manuscript, and the
# figures stay byte-identical when their data do not change.
PDF_META = {"CreationDate": None}
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results_rev1" / "analysis" / "overview"
ACCENT = matplotlib.colormaps["hot"](0.18)      # the dark red of the entropy rule in the other figures
EDGE, INK, SUB = "0.35", "0.0", "0.25"          # outlines, titles, secondary text
TITLE, TEXT = 7.5, 7.0                          # points, at the printed size
ROUND = "round,pad=0,rounding_size=9"
W, H = 1000, 522                                # drawing units; 1 unit = 0.005 inch
PAD, LINE, GAP = 13, 23, 26                     # inner margin, line pitch, gap between boxes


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


# The two figures share one layout: Fig. 4 draws AGLMFW, Fig. 3 draws AGLMF in the same boxes, so
# that a reader can compare them box by box. Fig. 3 stops at the dashed frame (AGLMF has no
# label-free configuration) and marks with grey markers the places where AGLMFW changes the method.
AGLMFW = {
    "row": [("Views", []),
            ("Graphs $M^{(v)}$", ["fitted to $A^{(v)}$,", "rows sum to 1"]),
            ("View losses", [r"$\ell_v=\mathcal{L}^{(v)}/\,(c_v\, s)$"]),
            (r"Weights $\alpha$", [r"$\min\ \Sigma_v\, \alpha^{(v)}\ell_v+\gamma R(\alpha)$"]),
            ("Consensus $H$", ["view $v$ counts", r"$\propto \alpha^{(v)}/\,c_v$"])],
    "frame": r"one run: one rule, one value of $\lambda$, one seed",
    # small bars per view, as in the Views box: losses (the noise view's is largest) and weights
    # (the noise view's is smallest)
    "losses": [10, 12, 14, 27], "weights": [29, 22, 17, 4],
    "loop": (r"repeat the four updates of $M^{(v)}$, $\alpha$, $H$ and $F^{(v)}$",
             "for the regularised rules and uniform weights, $J$ never rises"),
    "below": True, "grey": False, "file": "overview.pdf",
}
AGLMF = {
    "row": [("Views", []),
            ("Graphs $M^{(v)}$", ["fitted to $S^{(v)}$,", "rows sum to 1"]),
            (r"Residuals $r_v$", [r"$\|M^{(v)}-HF^{(v)\top}\|_F$"]),
            (r"Weights $w_v$", [r"$w_v\propto 1/\,r_v$"]),
            ("Consensus $H$", ["view $v$ counts", r"$\propto w_v$"])],
    "frame": r"one run: one value of $\lambda$, one seed",
    # residuals about equal, the noise view's slightly larger, so the inverse-residual weights give the
    # noise view about its share (0.91 times in Table 10 of the manuscript); a sketch, not data
    "losses": [14, 13, 15, 16], "weights": [27, 29, 25, 24],
    # AGLMF alternates three updates (H, F, M) and then sets w from the residuals: in its code the
    # cycle is H, F, M, w, the order of the loop drawn here; "four updates" belongs to Algorithm 3.1
    "loop": (r"repeat the updates of $M^{(v)}$, $w$, $H$ and $F^{(v)}$",
             "the inverse-residual weights carry no descent guarantee"),
    "below": False, "grey": True, "file": "aglmf_overview.pdf",
}
CROP = 142                                      # Fig. 3 keeps only the part above this height


def grey_marker(k, x, y, n):
    """A hollow grey marker: where AGLMFW changes AGLMF (the red markers of Fig. 4)."""
    k.ax.add_patch(Circle((x, y), 12, fc="white", ec="0.6", lw=1.1, zorder=5))
    k.ax.text(x, y - 0.5, str(n), ha="center", va="center", fontsize=TEXT, fontweight="bold", color="0.45",
              zorder=6)


def draw(spec) -> None:
    k = Sketch()
    ax = k.ax
    if not spec["below"]:                       # Fig. 3: the same coordinates, cropped below the frame
        k.fig.set_size_inches(W / 200, (H - CROP) / 200)
        ax.set_ylim(CROP, H)
        k.renderer = FigureCanvasAgg(k.fig).get_renderer()

    # one run, left to right; each box is as wide as the wider of its two texts, AGLMFW's and AGLMF's,
    # so that the two figures share their geometry
    row = spec["row"]
    widths = [max(k.box_width(t, ls), k.box_width(t2, ls2), 74)
              for (t, ls), (t2, ls2) in zip(AGLMFW["row"], AGLMF["row"])]
    x0 = (W - sum(widths) - GAP * (len(row) - 1)) / 2
    xs = [x0 + sum(widths[:i]) + GAP * i for i in range(len(row))]
    y, h = 252, 100

    # the dashed frame holds one run (Algorithm 3.1) and nothing else
    fb = 150                                    # bottom of the frame
    ax.add_patch(FancyBboxPatch((6, fb), W - 12, H - 6 - fb, boxstyle="round,pad=0,rounding_size=14",
                                fc="none", ec="0.45", lw=0.8, ls=(0, (4, 3))))
    ax.text(22, fb + 18, spec["frame"], ha="left", va="center",
            fontsize=TEXT, color=SUB)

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
    # small bars per view, as in the Views box: losses (or residuals) and weights
    k.bars(xs[2] + widths[2] / 2, y + 11, spec["losses"], "0.72")
    k.bars(xs[3] + widths[3] / 2, y + 11, spec["weights"], "0.42")
    for i in range(len(row) - 1):
        k.arrow([(xs[i] + widths[i], y + h / 2), (xs[i + 1], y + h / 2)])

    # labels below the consensus
    cx = xs[-1] + widths[-1] / 2
    lw_ = k.box_width("Labels", ["argmax of rows"])
    k.box(cx - lw_ / 2, 162, lw_, 64, "Labels", ["argmax of rows"])
    k.arrow([(cx, y), (cx, 226)])

    # the loop (contribution 3) returns through the embedding update, so it passes the four
    # updates of Algorithm 3.1 in their order: graphs, weights, consensus, embeddings
    gx = xs[1] + widths[1] / 2
    yl, fh = y + h + 62, 62                     # height of the loop, height of the embeddings box
    ftitle, flines = "Embeddings $F^{(v)}$", ["orthogonal Procrustes"]
    fw = k.box_width(ftitle, flines)
    fx = (gx + cx) / 2 - fw / 2
    k.box(fx, yl - fh / 2, fw, fh, ftitle, flines)
    k.arrow([(cx, y + h), (cx, yl), (fx + fw, yl)], color=ACCENT, lw=1.0)
    k.arrow([(fx, yl), (gx, yl), (gx, y + h)], color=ACCENT, lw=1.0)
    lx = (gx + cx) / 2
    l1, l2 = spec["loop"]
    ya2 = yl + fh / 2 + 20
    ya1 = ya2 + 24
    ax.text(lx, ya1, l1, ha="center", va="center", fontsize=TEXT, color=INK)
    ax.text(lx, ya2, l2, ha="center", va="center", fontsize=TEXT, color=INK)
    # marker 3 sits left of the wider loop text of the two figures, so it is in the same place in both
    m3 = (lx - max(k.width(s, TEXT) for s in AGLMFW["loop"] + AGLMF["loop"]) / 2 - 22, (ya1 + ya2) / 2)
    marks = [((xs[1], y + h), 1), ((xs[2], y + h), 1), ((xs[3], y + h), 2), (m3, 3)]
    if not spec["below"]:
        for (mx, my), n in marks:
            grey_marker(k, mx, my, n)
        save(k, spec["file"])
        return

    # below the frame, the label-free configuration (contribution 4) repeats the run for every
    # candidate configuration and keeps one. The text gives no protocol numbers (Section 4.3 of the
    # paper gives them); the grid is only a sketch of the candidates, with the one that is kept
    c1 = r"label-free configuration: repeat the run for each candidate rule, $\lambda$ and seed;"
    c2 = "keep the configuration with the smallest Ncut"
    s, g = 7, 2
    gwid = 13 * (s + g) - g
    tw = max(k.width(c1, TEXT), k.width(c2, TEXT))
    gx0, gy0 = (W - (gwid + 44 + tw)) / 2, 84
    for i in range(13):
        for j in range(5):
            ax.add_patch(Rectangle((gx0 + i * (s + g), gy0 + j * (s + g)), s, s,
                                   fc=ACCENT if (i, j) == (3, 3) else "0.78", ec="none"))
    tx = gx0 + gwid + 44
    ax.text(tx, 116, c1, ha="left", va="center", fontsize=TEXT, color=INK)
    ax.text(tx, 94, c2, ha="left", va="center", fontsize=TEXT, color=SUB)
    gc = gx0 + gwid / 2
    k.arrow([(gc, fb), (gc, gy0 + 5 * (s + g) - g + 2)])

    # practical guidance from the results (contribution 5)
    gl1 = "practical guidance (on these data sets):"
    gl2 = "sharpness matters more than the regulariser; the temperature is easy to set"
    gw = max(k.width(gl1, TEXT), k.width(gl2, TEXT)) + 2 * PAD
    k.ax.add_patch(FancyBboxPatch(((W - gw) / 2, 4), gw, 66, boxstyle=ROUND, fc="white", ec=EDGE, lw=0.7))
    ax.text(W / 2, 37 + LINE / 2, gl1, ha="center", va="center", fontsize=TEXT, color=INK)
    ax.text(W / 2, 37 - LINE / 2, gl2, ha="center", va="center", fontsize=TEXT, color=INK)
    k.arrow([(gc, gy0 - 2), (gc, 70)])

    for (mx, my), n in marks + [((tx - 22, 105), 4), (((W - gw) / 2, 70), 5)]:
        k.marker(mx, my, n)
    save(k, spec["file"])


def save(k, name) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    k.fig.savefig(OUT / name, metadata=PDF_META)
    plt.close(k.fig)
    print("wrote", OUT / name)


def main() -> None:
    draw(AGLMFW)                                # Fig. 4
    draw(AGLMF)                                 # Fig. 3


if __name__ == "__main__":
    main()
