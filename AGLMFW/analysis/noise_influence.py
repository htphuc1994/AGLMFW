"""Effective influence of the appended pure-noise view on the consensus embedding H.

The weights alpha are not the whole story. In the revised model the update of H weights view v by
    w_v = (alpha_v / c_v) / sum_u (alpha_u / c_u),    c_v = ||A_v||_F^2,
where A_v is the row-normalised target graph (AGLMFW.m: the symmetrically normalised input graph
without its diagonal, each row divided by its sum). A view whose graph has little energy therefore
keeps more influence on H than its alpha suggests, and uniform alpha does not mean uniform influence.

This script rebuilds c_v from the cached input graphs of the noise experiment (the graphs AGLMFW
used, results_rev1/cache/<dataset>_noise1.mat), and turns the final alpha of every run in
runs_noise_v3_*.csv into the noise view's alpha and w, each as a multiple of its uniform share 1/V.

Writes results_rev1/analysis/noise_influence/:
    energy.csv   c_v of every view, and c_v relative to the mean over the views
    runs.csv     one row per run: dataset, rule, lambda, seed, alpha_share, w_share
    report.txt   per data set and rule at lambda = 1, and the summary used in the paper

    python3 analysis/noise_influence.py
"""
import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio
import scipy.sparse as sp

DATASETS = ["3sources", "BRCA", "CESC", "COIL20", "NGs", "NUS", "ORL", "Scene", "Yale"]
MAIN_RULES = ["Uniform", "InverseResidual", "Entropy", "Quadratic", "Sparsemax", "Entmax15", "Hedge"]


def energies(cache_file: Path) -> np.ndarray:
    """c_v = ||A_v||_F^2 with A_v = diag(S_v 1)^-1 S_v on the edges, as in AGLMFW.m (target 'rownorm')."""
    graphs = sio.loadmat(cache_file)["SsSparse"].ravel()
    c = []
    for s in graphs:
        s = sp.csr_matrix(s, dtype=float)
        s.setdiag(0)
        s.eliminate_zeros()
        a = sp.csr_matrix(sp.diags(1.0 / np.asarray(s.sum(axis=1)).ravel()) @ s)
        c.append(float(np.sum(a.data ** 2)))
    return np.array(c)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(Path(__file__).resolve().parents[1] / "results_rev1"))
    args = ap.parse_args()
    R = Path(args.results)
    out = R / "analysis" / "noise_influence"
    out.mkdir(parents=True, exist_ok=True)

    erows, rrows = [], []
    for ds in DATASETS:
        c = energies(R / "cache" / f"{ds}_noise1.mat")
        for v, cv in enumerate(c, 1):
            erows.append(dict(dataset=ds, view=v, noise=(v == len(c)), c=cv, c_rel=cv / c.mean()))
        files = sorted(glob.glob(str(R / f"runs_noise_v3_{ds}*.csv")))
        d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        d = d[d["noiseView"] == 1].drop_duplicates(subset=["dataset", "rule", "lambda", "seed"])
        for _, r in d.iterrows():
            a = np.array([float(x) for x in str(r["alpha"]).strip(";").split(";")])
            if len(a) != len(c):
                raise ValueError(f"{ds}: {len(a)} weights but {len(c)} graphs")
            w = (a / c) / (a / c).sum()
            rrows.append(dict(dataset=ds, rule=r["rule"], **{"lambda": r["lambda"]}, seed=r["seed"],
                              alpha_share=a[-1] * len(a), w_share=w[-1] * len(w)))
    e, runs = pd.DataFrame(erows), pd.DataFrame(rrows)
    e.to_csv(out / "energy.csv", index=False)
    runs.to_csv(out / "runs.csv", index=False)

    # report: lambda = 1, main-text rules, mean over the seeds
    r1 = runs[runs["lambda"] == 1]
    a = r1.groupby(["dataset", "rule"])["alpha_share"].mean().unstack()[MAIN_RULES]
    w = r1.groupby(["dataset", "rule"])["w_share"].mean().unstack()[MAIN_RULES]
    cn = e[e.noise].set_index("dataset")["c_rel"]
    lines = ["Noise view at lambda = 1, mean over ten seeds, as a multiple of its uniform share 1/V.",
             "", "Energy of the noise view's graph relative to the mean over the views:",
             cn.round(2).to_string(), "", "alpha (weight):", a.round(2).to_string(), "",
             "w (weight in the update of H):", w.round(2).to_string(), ""]
    adaptive = [r for r in MAIN_RULES if r != "Uniform"]
    above = [(ds, r, w.loc[ds, r]) for ds in DATASETS for r in adaptive if w.loc[ds, r] >= 0.995]
    below_unif = all(w.loc[ds, r] <= w.loc[ds, "Uniform"] + 1e-9 for ds in DATASETS for r in adaptive)
    lines += [f"alpha below the uniform share for every adaptive rule and data set: "
              f"{bool((a[adaptive] < 1).all().all())} (max {a[adaptive].max().max():.3f})",
              "w at or above the uniform share (>= 0.995): "
              + (", ".join(f"{ds} {r} {x:.2f}" for ds, r, x in above) if above else "none"),
              f"w of every adaptive rule at most that of uniform alpha, on every data set: {below_unif}",
              f"uniform alpha: w from {w['Uniform'].min():.2f} to {w['Uniform'].max():.2f}",
              "", "Mean over the nine data sets (the Corrected columns of tab_noise.tex):",
              pd.DataFrame({"alpha": a.mean(), "w": w.mean()}).round(2).to_string()]
    (out / "report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("wrote", out)


if __name__ == "__main__":
    main()
