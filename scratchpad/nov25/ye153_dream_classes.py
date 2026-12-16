"""The yeast eval panel on the classes the DREAM test set already carries.

ye150 built GC buckets and activity strata because no yeast panel was thought to exist, and
reported evoaug-style perturbations as unbuildable: a generated set needs an oracle, and no
yeast oracle checkpoint exists. That was wrong in a way worth recording. The DREAM test set
ships with nine MEASURED classes -- including motif_perturbation and motif_tiling, which are
exactly the perturbation family, with real labels and no oracle required.

So the panel is scored the same way as the human one, on sets that already exist:

    native_genomic      held-out genomic sequence           (n=578)
    motif_perturbation  motifs altered in place             (n=3,288)
    motif_tiling        a motif walked along the sequence   (n=2,626)
    random              random sequence                     (n=6,349)
    high/low_expression the activity extremes               (n=968 / 997)
    snv                 single-variant effects              (n=46,641)
    challenging         sequences chosen to be hard         (n=1,953)

Discrimination is between-model sd over seed sd, so models must differ in training size and
seed; the cells below vary both.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

BASES = {"A": 0, "C": 1, "G": 2, "T": 3}
CLASSES = [
    "native_genomic",
    "motif_perturbation",
    "motif_tiling",
    "random",
    "high_expression",
    "low_expression",
    "snv",
    "challenging",
    "unassigned",
]


def onehot(seqs, width):
    x = np.zeros((len(seqs), 4, width), np.float32)
    for i, s in enumerate(seqs):
        for j, c in enumerate(str(s)[:width]):
            k = BASES.get(c)
            if k is not None:
                x[i, k, j] = 1.0
    return x


def pearson(a, b):
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 8 or a[m].std() == 0 or b[m].std() == 0:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


class Net(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.b = nn.Sequential(
            nn.Conv1d(4, 128, 7, padding=3),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Conv1d(128, 128, 5, padding=2),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Conv1d(128, 64, 3, padding=1),
            nn.ReLU(),
            nn.BatchNorm1d(64),
        )
        self.h = nn.Sequential(
            nn.Flatten(), nn.Linear(64 * width, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, 1)
        )

    def forward(self, x):
        return self.h(self.b(x))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/yeast/train.txt")
    ap.add_argument("--eval-classes", default="data/yeast/eval_classes_v2.npz")
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    seqs, ys = [], []
    with open(a.train) as fh:
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) < 2:
                continue
            try:
                v = float(p[1])
            except ValueError:
                continue
            seqs.append(p[0])
            ys.append(v)
            if len(seqs) >= a.n * 3:
                break
    rng = np.random.default_rng(a.seed)
    ix = rng.permutation(len(seqs))[: a.n]
    seqs = [seqs[i] for i in ix]
    Y = np.asarray(ys, np.float32)[ix]
    width = len(seqs[0])
    print(f"train {len(seqs):,} sequences of width {width}", flush=True)

    torch.manual_seed(a.seed)
    X = torch.from_numpy(onehot(seqs, width))
    T = torch.from_numpy(Y[:, None])
    net = Net(width).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=0.01)
    sch = torch.optim.lr_scheduler.OneCycleLR(
        opt, 2e-3, total_steps=max(1, a.epochs * ((len(X) + 1023) // 1024))
    )
    lossf = nn.MSELoss()
    for ep in range(a.epochs):
        net.train()
        perm = torch.randperm(len(X))
        for s in range(0, len(X), 1024):
            j = perm[s : s + 1024]
            opt.zero_grad()
            lossf(net(X[j].to(dev)), T[j].to(dev)).backward()
            opt.step()
            sch.step()

    z = np.load(a.eval_classes, allow_pickle=True)
    te_seq = [str(s) for s in z["sequences"]]
    te_y = np.asarray(z["labels"], float)
    net.eval()
    P = []
    with torch.no_grad():
        Xe = onehot(te_seq, width)
        for s in range(0, len(Xe), 2048):
            P.append(net(torch.from_numpy(Xe[s : s + 2048]).to(dev)).cpu().numpy())
    P = np.concatenate(P).ravel()

    row = {
        "_n_train": a.n,
        "_seed": a.seed,
        "all": pearson(P, te_y),
        "all_mse": float(np.mean((P - te_y) ** 2)),
    }
    for c in CLASSES:
        k = f"cls_{c}"
        if k not in z.files:
            continue
        idx = np.asarray(z[k], int)
        row[c] = pearson(P[idx], te_y[idx])
        row[f"{c}_mse"] = float(np.mean((P[idx] - te_y[idx]) ** 2))
        row[f"{c}_var"] = float(np.var(te_y[idx]))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(row, indent=1))
    print(f"-> {a.out}")
    for c in ["all"] + CLASSES:
        if c in row and np.isfinite(row[c]):
            print(f"  {c:<22}r={row[c]:.4f}  mse={row.get(f'{c}_mse', float('nan')):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
