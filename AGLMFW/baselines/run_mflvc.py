"""MFLVC (Xu et al., CVPR 2022) under the revision protocol.

Uses the authors' network.py, loss.py and metric.py (baselines_src/MFLVC) unchanged and follows
their train.py step by step with its default settings: 200 reconstruction epochs, 50 contrastive
epochs, k-means pseudo-labels, 50 fine-tuning epochs, batch size 256, learning rate 3e-4,
feature dimensions 512 and 128, temperatures 0.5 and 1.0. The final labels are the arg-max of the
views' averaged soft assignments (metric.inference), taken at the last epoch as in train.py; the
labels are never used for training or selection. Changes needed to run it on our data: views are
min-max scaled as in the authors' loaders; the batch size is capped at the number of samples (the
authors' data sets all have more than 256); seeds 1-10 replace the per-data-set seeds that
train.py hard-codes; it runs on the CPU.

Writes one row per run to labels_base_MFLVC.csv and timings to times_base_MFLVC.csv;
score_labels.m turns them into runs_base_MFLVC.csv with the same metrics code as every method.

Usage: python run_mflvc.py --datasets CESC 3sources ... --seeds 1 2 ... [--threads 2]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import scipy.io
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1] / "baselines_src" / "MFLVC"
sys.path.insert(0, str(SRC))
from loss import Loss            # noqa: E402  (the authors' code)
from metric import inference     # noqa: E402
from network import Network      # noqa: E402

DEVICE = torch.device("cpu")


class MultiView(Dataset):
    def __init__(self, views, y):
        self.views = [torch.from_numpy(v) for v in views]
        self.y = torch.from_numpy(y)

    def __len__(self):
        return self.y.shape[0]

    def __getitem__(self, idx):
        return [v[idx] for v in self.views], self.y[idx], torch.tensor(idx).long()


def load(path: Path):
    m = scipy.io.loadmat(str(path))
    X = next(m[k] for k in ["fea", "X", "data"] if k in m)
    y = next(m[k] for k in ["gt", "Y", "gnd", "label", "labels"] if k in m)
    views = [np.asarray(X.flat[i], dtype=np.float64) for i in range(X.size)]
    views = [v.toarray() if hasattr(v, "toarray") else v for v in views]
    views = [MinMaxScaler().fit_transform(v).astype(np.float32) for v in views]
    y = np.asarray(y).ravel()
    y = (np.unique(y, return_inverse=True)[1]).astype(np.int64)
    return views, y


def match(y_true, y_pred):
    """As in the authors' train.py: map predicted clusters to pseudo-labels."""
    y_true = y_true.astype(np.int64); y_pred = y_pred.astype(np.int64)
    D = max(y_pred.max(), y_true.max()) + 1
    w = np.zeros((D, D), dtype=np.int64)
    for i in range(y_pred.size):
        w[y_pred[i], y_true[i]] += 1
    row_ind, col_ind = linear_sum_assignment(w.max() - w)
    new_y = np.zeros(y_true.shape[0])
    for i in range(y_pred.size):
        for j in row_ind:
            if y_true[i] == col_ind[j]:
                new_y[i] = row_ind[j]
    return torch.from_numpy(new_y).long().view(-1)


def run_once(views, y, seed, a):
    torch.manual_seed(seed); np.random.seed(seed)
    data = MultiView(views, y)
    n, view, k = len(y), len(views), int(y.max()) + 1
    bs = min(a.batch_size, n)
    loader = DataLoader(data, batch_size=bs, shuffle=True, drop_last=True)
    full = DataLoader(data, batch_size=n, shuffle=False)
    model = Network(view, [v.shape[1] for v in views], a.feature_dim, a.high_feature_dim, k, DEVICE).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=a.learning_rate, weight_decay=0.0)
    crit = Loss(bs, k, a.temperature_f, a.temperature_l, DEVICE).to(DEVICE)
    mse = torch.nn.MSELoss()
    for _ in range(a.mse_epochs):                                   # pretrain
        for xs, _, _ in loader:
            opt.zero_grad()
            _, _, xrs, _ = model(xs)
            sum(mse(xs[v], xrs[v]) for v in range(view)).backward()
            opt.step()
    for _ in range(a.con_epochs):                                   # contrastive_train
        for xs, _, _ in loader:
            opt.zero_grad()
            hs, qs, xrs, _ = model(xs)
            terms = []
            for v in range(view):
                for w in range(v + 1, view):
                    terms.append(crit.forward_feature(hs[v], hs[w]))
                    terms.append(crit.forward_label(qs[v], qs[w]))
                terms.append(mse(xs[v], xrs[v]))
            sum(terms).backward()
            opt.step()
    model.eval()                                                    # make_pseudo_label
    with torch.no_grad():
        xs, _, _ = next(iter(full))
        hs, _, _, _ = model.forward(xs)
    pseudo = [KMeans(n_clusters=k, n_init=100).fit_predict(MinMaxScaler().fit_transform(h.numpy()))
              for h in hs]
    model.train()
    ce = torch.nn.CrossEntropyLoss()
    for _ in range(a.tune_epochs):                                  # fine_tuning
        for xs, _, _ in full:
            opt.zero_grad()
            _, qs, _, _ = model(xs)
            terms = []
            for v in range(view):
                q = torch.argmax(qs[v].detach(), dim=1).numpy()
                terms.append(ce(qs[v], match(pseudo[v], q)))
            sum(terms).backward()
            opt.step()
    total_pred, _, _, _, _ = inference(full, model, DEVICE, view, n)
    return total_pred + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(1, 11)))
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", default=str(HERE.parent / "results_rev1"))
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--learning_rate", type=float, default=3e-4)
    ap.add_argument("--temperature_f", type=float, default=0.5)
    ap.add_argument("--temperature_l", type=float, default=1.0)
    ap.add_argument("--mse_epochs", type=int, default=200)
    ap.add_argument("--con_epochs", type=int, default=50)
    ap.add_argument("--tune_epochs", type=int, default=50)
    ap.add_argument("--feature_dim", type=int, default=512)
    ap.add_argument("--high_feature_dim", type=int, default=128)
    ap.add_argument("--tag", default="base_MFLVC")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    out = Path(a.out)
    lab_file, time_file = out / f"labels_{a.tag}.csv", out / f"times_{a.tag}.csv"
    hyper = (f"epochs={a.mse_epochs}/{a.con_epochs}/{a.tune_epochs};batch={a.batch_size};"
             f"lr={a.learning_rate};dims={a.feature_dim}/{a.high_feature_dim}")
    data_dir = HERE.parents[1] / "datasets"
    for ds in a.datasets:
        views, y = load(data_dir / f"{ds}.mat")
        for seed in a.seeds:
            t0 = time.time()
            lab = run_once(views, y, seed, a)
            dt = time.time() - t0
            with open(lab_file, "a") as fh:
                fh.write(f"{ds},MFLVC,-,0,{seed},0,{hyper},{';'.join(str(int(x)) for x in lab)};\n")
            with open(time_file, "a") as fh:
                fh.write(f"{ds},{seed},{dt:.3f}\n")
            print(f"{ds:9s} MFLVC seed={seed:<3d} {dt:.1f}s", flush=True)


if __name__ == "__main__":
    main()
