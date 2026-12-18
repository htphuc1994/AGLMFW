"""Side-by-side summary of the three model versions, from the outputs of select_and_test.py.

  sym  symmetric fidelity target (the submitted model)      analysis/grid/, analysis/noise_sym/
  rn   row-normalised target                                analysis/rn/, analysis/noise_rn/
  v3   row-normalised target, shifted smoothing, per-view energy scaling
                                                            analysis/v3/, analysis/noise_v3/
For each version and dataset: mean ACC of the configuration chosen by Ncut (no labels), the oracle
(best configuration in hindsight) and the Spearman correlation between Ncut and ACC. The original
AGLMF is added for reference, read straight from its run files (runs_aglmf_*, runs_aglmfnoise_*).
Each "mean" row averages over the datasets for which every column has a value, and says which
datasets it leaves out. Run select_and_test.py for each prefix first.

Usage (from the AGLMFW folder):  python3 analysis/compare_versions.py
Output: results_rev1/analysis/versions_summary.txt
"""
import glob
from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).resolve().parents[1] / "results_rev1"
VERSIONS = {"symmetric (submitted)": ("grid", "noise_sym"),
            "row-normalised": ("rn", "noise_rn"),
            "corrected (v3)": ("v3", "noise_v3")}


def load(tag: str, what: str):
    f = RESULTS / "analysis" / tag / what
    return pd.read_csv(f).set_index("dataset") if f.exists() else None


def aglmf_acc(pattern: str):
    """Mean ACC of the original AGLMF per dataset, from its run files (duplicates dropped)."""
    frames = [pd.read_csv(f) for f in sorted(glob.glob(str(RESULTS / pattern)))]
    frames = [f for f in frames if not f.empty]
    if not frames:
        return None
    d = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["dataset", "seed"])
    return d.groupby("dataset")["ACC"].mean()


def with_mean(t: pd.DataFrame):
    """Append a mean row over the datasets with every column present, and describe it."""
    complete = t.dropna().index
    t = t.copy()
    t.loc["mean"] = t.loc[complete].mean()
    missing = sorted(set(t.index[:-1]) - set(complete))
    return t, ("" if not missing else f"  (mean leaves out {', '.join(missing)}: a column has no value there)")


def main() -> None:
    lines = []
    for cond, idx in (("clean data", 0), ("with an appended noise view", 1)):
        acc, oracle, corr = {}, {}, {}
        for name, tags in VERSIONS.items():
            s = load(tags[idx], "selection.csv")
            c = load(tags[idx], "criterion_vs_acc_spearman.csv")
            if s is None:
                continue
            acc[name] = s["ncut_ACC"]
            oracle[name] = s["oracle_ACC"]
            if c is not None:
                corr[name] = c["ncut"]
        if not acc:
            continue
        t = pd.DataFrame(acc)
        base = aglmf_acc("runs_aglmf_*.csv" if idx == 0 else "runs_aglmfnoise_*.csv")
        if base is not None:
            t.insert(0, "AGLMF (original)", base.reindex(t.index))
        t, nt = with_mean(t)
        o, no = with_mean(pd.DataFrame(oracle))
        r, nr = with_mean(pd.DataFrame(corr))
        f3 = lambda x: f"{x:.3f}"
        lines += [f"== {cond} ==",
                  "Mean ACC of the configuration selected by Ncut (no labels); the original AGLMF for reference" + nt,
                  t.to_string(float_format=f3), "",
                  "Oracle: best configuration of each version in hindsight" + no, o.to_string(float_format=f3), "",
                  "Spearman correlation between Ncut and ACC across configurations" + nr,
                  r.to_string(float_format=f3), ""]
    text = "\n".join(lines) + "\n"
    (RESULTS / "analysis" / "versions_summary.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
