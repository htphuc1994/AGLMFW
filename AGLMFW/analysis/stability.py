"""Stability of the partitions and spread of the view weights (Reviewer 6, comment 9).

For each data set, compares the original AGLMF with AGLMFW in the configuration chosen without
labels (results_rev1/analysis/v3/selection.csv, written by select_and_test.py --prefix v3):

  seed stability    mean NMI over all pairs of seeds between the partitions of the 10 seeds;
  noise stability   mean NMI, over the seeds, between the partition on clean data and the partition
                    after appending the pure-noise view, with the same configuration and seed;
  effective views   exp of the entropy of the learned view weights, exp(-sum_v a_v ln a_v), mean over
                    the seeds (AGLMFW only: the AGLMF code does not report its weights).

NMI uses the arithmetic normalisation of the paper, 2 I(A;B) / (H(A) + H(B)), the form that
ClusteringMeasure/compute_nmi.m computes for every NMI value in the tables.

Reads results_rev1/labels_{v3,noise_v3,aglmf,aglmfnoise}*.csv and runs_v3_*.csv.
Outputs: results_rev1/analysis/stability/stability.csv and report.txt.

    python3 analysis/stability.py
"""
import argparse
import glob
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import normalized_mutual_info_score

DATASETS = ["3sources", "BRCA", "CESC", "COIL20", "NGs", "NUS", "ORL", "Scene", "Yale"]
KEY = ["dataset", "method", "rule", "lambda", "seed", "noiseView", "hyper"]


def nmi(a, b) -> float:
    return normalized_mutual_info_score(a, b, average_method="arithmetic")


def read_labels(results: Path, pattern: str) -> pd.DataFrame:
    """Label files have no header: the run key, then the labels separated by semicolons."""
    rows, files = [], sorted(glob.glob(str(results / pattern)))
    if not files:
        raise SystemExit(f"no partitions ({pattern}): they are not in the repository; repeat the experiments first")
    for f in files:
        with open(f) as fh:
            for line in fh:
                p = line.rstrip("\n").split(",", 7)
                if len(p) == 8 and p[7].strip(";"):
                    rows.append(p[:3] + [float(p[3]), int(p[4]), int(p[5]), p[6],
                                         np.array([int(x) for x in p[7].strip(";").split(";")])])
    d = pd.DataFrame(rows, columns=KEY + ["labels"])
    return d.drop_duplicates(subset=KEY)


def by_seed(d: pd.DataFrame) -> pd.Series:
    return d.drop_duplicates(subset=["seed"]).set_index("seed")["labels"].sort_index()


def seed_stability(parts: pd.Series) -> float:
    return float(np.mean([nmi(parts[i], parts[j]) for i, j in itertools.combinations(parts.index, 2)]))


def noise_stability(clean: pd.Series, noisy: pd.Series) -> tuple:
    seeds = sorted(set(clean.index) & set(noisy.index))
    return float(np.mean([nmi(clean[s], noisy[s]) for s in seeds])), len(seeds)


def effective_views(alpha: str) -> float:
    w = np.array([float(x) for x in str(alpha).split(";")])
    w = w[w > 0] / w[w > 0].sum()
    return float(np.exp(-(w * np.log(w)).sum()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(Path(__file__).resolve().parents[1] / "results_rev1"))
    args = ap.parse_args()
    R = Path(args.results)
    out = R / "analysis" / "stability"
    out.mkdir(parents=True, exist_ok=True)

    sel = pd.read_csv(R / "analysis" / "v3" / "selection.csv").set_index("dataset")
    v3, nv3 = read_labels(R, "labels_v3_*.csv"), read_labels(R, "labels_noise_v3_*.csv")
    ag, nag = read_labels(R, "labels_aglmf_*.csv"), read_labels(R, "labels_aglmfnoise*.csv")
    runs = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(R / "runs_v3_*.csv")))])
    runs = runs.drop_duplicates(subset=KEY)

    rows = []
    for ds in DATASETS:
        rule, lam = sel.loc[ds, "ncut_choice"].split(" lam=")
        lam = float(lam)
        pick = lambda d: d[(d.dataset == ds) & (d.rule == rule) & (d["lambda"] == lam)]
        c, n = by_seed(pick(v3)), by_seed(pick(nv3))
        ca, na = by_seed(ag[ag.dataset == ds]), by_seed(nag[nag.dataset == ds])
        alpha = pick(runs)["alpha"]
        n_views = len(str(alpha.iloc[0]).split(";"))
        for method, clean, noisy, ev in [("AGLMF", ca, na, np.nan),
                                         ("AGLMFW", c, n, alpha.map(effective_views).mean())]:
            ns, pairs = noise_stability(clean, noisy)
            if len(clean) != 10 or pairs != 10:
                raise SystemExit(f"{ds} {method}: {len(clean)} clean seeds, {pairs} clean/noisy pairs")
            rows.append(dict(dataset=ds, method=method, config="" if method == "AGLMF" else f"{rule} lam={lam:g}",
                             seed_stability=seed_stability(clean), noise_stability=ns,
                             effective_views=ev, n_views=n_views))
    t = pd.DataFrame(rows)
    t.to_csv(out / "stability.csv", index=False)

    lines = ["Stability of the partitions and spread of the weights (clean data, 10 seeds).", ""]
    lines.append(t.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    lines += ["", "Means over the nine data sets:"]
    for m, g in t.groupby("method"):
        lines.append(f"  {m:7s} seed stability {g.seed_stability.mean():.3f}, "
                     f"noise stability {g.noise_stability.mean():.3f}")
    w = t[t.method == "AGLMFW"].set_index("dataset")
    a = t[t.method == "AGLMF"].set_index("dataset")
    lines.append("  AGLMFW less stable across seeds on: "
                 + ", ".join(ds for ds in DATASETS if w.seed_stability[ds] < a.seed_stability[ds]))
    lines.append("  AGLMFW less stable under the noise view on: "
                 + ", ".join(ds for ds in DATASETS if w.noise_stability[ds] < a.noise_stability[ds]))
    gap = (w.n_views - w.effective_views)
    lines.append("  views minus effective views: "
                 + ", ".join(f"{ds} {gap[ds]:.2f}" for ds in DATASETS))
    (out / "report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
