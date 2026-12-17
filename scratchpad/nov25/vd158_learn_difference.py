"""Can a model learn the complex-vs-defined difference, and how does that compare to carbon?

The correlation says complex vs defined is the NARROWEST contrast we have measured (0.978
against 0.776-0.880 for carbon sources). Before that retires the dataset, it is worth asking
the question the corpus actually cares about: how well can a model PREDICT the difference.
A narrow contrast could still be highly learnable if what little difference exists is
sequence-driven rather than noise, and a wide one can be unlearnable if it is mostly assay
noise -- the yeast MSE work already showed r_diff of 0.32 coexisting with negative variance
explained.

The design is forced by the data. The two media were assayed on SEPARATE random libraries
with no shared sequences, so a joint two-output model cannot be trained the way the carbon
pairs can. Instead one model is trained per medium and the difference is taken between their
predictions, evaluated on the sequences that DO appear in both (native promoters and the
overlapping random test sets). That is a weaker setup than joint training -- two independent
errors instead of one shared trunk -- so it gives a LOWER bound on learnability, which is the
right direction for a claim that the dataset is not worth switching to.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

BASES = {"A": 0, "C": 1, "G": 2, "T": 3}
D = "/grid/koo/home/christen/vaishnav2022"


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
    def __init__(self, width, out=1):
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
            nn.Flatten(),
            nn.Linear(64 * width, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, out),
        )

    def forward(self, x):
        return self.h(self.b(x))


def read_train(fn, limit, width):
    seqs, ys = [], []
    with open(f"{D}/{fn}") as fh:
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) < 2:
                continue
            try:
                v = float(p[1])
            except ValueError:
                continue
            if len(p[0]) < width:
                continue
            seqs.append(p[0][:width])
            ys.append(v)
            if len(seqs) >= limit:
                break
    return seqs, np.asarray(ys, np.float32)


def train(seqs, y, width, epochs, dev, seed):
    torch.manual_seed(seed)
    X = torch.from_numpy(onehot(seqs, width))
    T = torch.from_numpy(y[:, None])
    net = Net(width).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=0.01)
    sch = torch.optim.lr_scheduler.OneCycleLR(
        opt, 2e-3, total_steps=max(1, epochs * ((len(X) + 1023) // 1024))
    )
    lf = nn.MSELoss()
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(X))
        for s in range(0, len(X), 1024):
            j = perm[s : s + 1024]
            opt.zero_grad()
            lf(net(X[j].to(dev)), T[j].to(dev)).backward()
            opt.step()
            sch.step()
    return net


def predict(net, seqs, width, dev):
    net.eval()
    P = []
    X = onehot(seqs, width)
    with torch.no_grad():
        for s in range(0, len(X), 2048):
            P.append(net(torch.from_numpy(X[s : s + 2048]).to(dev)).cpu().numpy())
    return np.concatenate(P).ravel()


def shared_eval(width):
    """Sequences measured in BOTH media: natives, plus the overlapping random test sets."""

    def load_csv(fn):
        out = {}
        with open(f"{D}/{fn}") as fh:
            for row in csv.DictReader(fh):
                s = (row.get("sequence") or "").strip()
                try:
                    out[s] = float(row["Measured Expression"])
                except (KeyError, ValueError, TypeError):
                    pass
        return out

    a, b = load_csv("Native_complex.csv"), load_csv("Native_defined.csv")
    nat = sorted(set(a) & set(b))
    cx = {}
    with open(f"{D}/Random_testdata_complex_media.txt") as fh:
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 2:
                try:
                    cx[p[0].strip()] = float(p[1])
                except ValueError:
                    pass
    df = {}
    with open(f"{D}/Random_testdata_defined_media.csv") as fh:
        for row in csv.DictReader(fh):
            s = (row.get("seq110") or "").strip()
            try:
                df[s] = float(row["meanEL"])
            except (KeyError, ValueError, TypeError):
                pass
    rnd = sorted(set(cx) & set(df))
    sets = {}
    if nat:
        sets["native"] = (nat, np.array([a[s] for s in nat]), np.array([b[s] for s in nat]))
    if rnd:
        sets["random"] = (rnd, np.array([cx[s] for s in rnd]), np.array([df[s] for s in rnd]))
    return sets


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2_000_000)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--width", type=int, default=110)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    res = {"n_train": a.n, "epochs": a.epochs, "seed": a.seed}
    nets = {}
    for medium, fn in (
        ("complex", "complex_media_training_data_Glu.txt"),
        ("defined", "defined_media_training_data_SC_Ura.txt"),
    ):
        s, y = read_train(fn, a.n, a.width)
        print(f"{medium}: {len(s):,} training sequences", flush=True)
        nets[medium] = train(s, y, a.width, a.epochs, dev, a.seed)

    for name, (seqs, ya, yb) in shared_eval(a.width).items():
        pa = predict(nets["complex"], seqs, a.width, dev)
        pb = predict(nets["defined"], seqs, a.width, dev)
        md, pd_ = ya - yb, pa - pb
        res[name] = {
            "n": len(seqs),
            "r_complex": pearson(pa, ya),
            "r_defined": pearson(pb, yb),
            "r_measured_between_media": pearson(ya, yb),
            "r_difference": pearson(pd_, md),
            "var_explained_difference": float(1 - np.mean((pd_ - md) ** 2) / np.var(md)),
            "sd_measured_difference": float(md.std()),
        }
        r = res[name]
        print(f"\n{name} (n={r['n']:,})")
        print(f"  level accuracy   complex {r['r_complex']:.4f}  defined {r['r_defined']:.4f}")
        print(f"  the two media agree at r={r['r_measured_between_media']:.4f} (measured)")
        print(
            f"  DIFFERENCE       r={r['r_difference']:.4f}  "
            f"variance explained {r['var_explained_difference']:+.3f}"
        )
    print("\nfor comparison, de Boer carbon pairs trained jointly (yl151, 1M each):")
    print("  galactose vs glycerol  r_diff 0.3248   variance explained -0.063")
    print("  glucose  vs glycerol   r_diff 0.2874   variance explained -0.153")
    print("  glucose  vs galactose  r_diff 0.1046   variance explained -0.340")
    print("NOTE: two independent models here against one joint model there, so this is a")
    print("LOWER bound on what complex-vs-defined could reach.")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(f"\n-> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
