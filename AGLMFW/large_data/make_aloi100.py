"""Build ALOI100.mat, the large-scale multi-view test set for the revision (reviewer comment R11.3).

Source: ELKI multi-view feature files for the Amsterdam Library of Object Images (ALOI),
Zenodo record 10.5281/zenodo.6355684 (CC BY 4.0). Download the five files below into one folder:

    for f in aloi-125d.csv.gz aloi-hsb-4x4x4.csv.gz aloi-haralick-1.csv.gz \
             aloi-colorsim77.arff.gz; do
      curl -L -o "$f" "https://zenodo.org/api/records/6355684/files/$f/content"
    done

The data set keeps objects 1 to 100 (about 108 images each) and four views, as in the ALOI-100
benchmark used in the multi-view clustering literature:
    colour similarity to 77 reference colours, 13 Haralick texture features,
    HSB histogram (4x4x4 = 64 bins), RGB histogram (5x5x5 = 125 bins).
Rows are matched across views by image path. Each feature is min-max scaled to [0, 1] over the
kept samples, because the Haralick features span about 13 orders of magnitude and AGLMF's
per-sample z-scoring would otherwise be dominated by one feature.

Usage:  python3 -I make_aloi100.py <folder with the .gz files> <output .mat>
Writes X (1-by-4 cell of n-by-d matrices) and Y (n-by-1 object labels 1..100).
"""
import gzip
import sys

import numpy as np
from scipy.io import savemat

N_OBJECTS = 100
VIEWS = [  # (file, kind, name)
    ("aloi-colorsim77.arff.gz", "arff", "colour similarity (77)"),
    ("aloi-haralick-1.csv.gz", "csv", "Haralick (13)"),
    ("aloi-hsb-4x4x4.csv.gz", "csv", "HSB 4x4x4 (64)"),
    ("aloi-125d.csv.gz", "csv", "RGB 5x5x5 (125)"),
]


def object_of(path):
    """Object number from an image path such as "937/937_r70.png"."""
    return int(path.strip().strip('"').split("/")[0])


def read_view(fname, kind):
    """Return {image path: feature vector} for the kept objects."""
    rows = {}
    with gzip.open(fname, "rt") as fh:
        if kind == "arff":
            for line in fh:
                if line.strip().lower() == "@data":
                    break
            for line in fh:
                if not line.strip():
                    continue
                parts = [p.strip() for p in line.split(",")]
                path = parts[-1].strip('"')
                if object_of(path) <= N_OBJECTS:
                    rows[path] = np.array(parts[:-1], dtype=float)
        else:
            for line in fh:
                parts = line.split()
                path = parts[-1].strip('"')
                if object_of(path) <= N_OBJECTS:
                    rows[path] = np.array(parts[:-2], dtype=float)
    return rows


def main(folder, out):
    views = [read_view(f"{folder}/{f}", kind) for f, kind, _ in VIEWS]
    paths = sorted(set.intersection(*(set(v) for v in views)),
                   key=lambda p: (object_of(p), p))
    X = []
    for v, (_, _, name) in zip(views, VIEWS):
        A = np.vstack([v[p] for p in paths])
        lo, hi = A.min(axis=0), A.max(axis=0)
        span = np.where(hi > lo, hi - lo, 1.0)
        A = (A - lo) / span
        A = A[:, hi > lo]                        # drop constant features
        X.append(A)
        print(f"{name:24s} {A.shape[0]} x {A.shape[1]}")
    Y = np.array([object_of(p) for p in paths], dtype=float).reshape(-1, 1)
    cell = np.empty((1, len(X)), dtype=object)
    for i, A in enumerate(X):
        cell[0, i] = A
    savemat(out, {"X": cell, "Y": Y}, do_compression=True)
    counts = np.bincount(Y[:, 0].astype(int))[1:]
    print(f"{len(paths)} samples, {len(counts)} objects, {counts.min()} to {counts.max()} images each")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
