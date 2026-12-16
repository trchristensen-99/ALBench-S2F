"""A yeast eval panel, built the way the human one was: by discrimination, not by difficulty.

The human panel was chosen on between-corpus sd divided by replicate sd -- a set that every
corpus fails equally tells you nothing, however hard it is. The yeast arm has no equivalent,
so its endpoints are currently assumed rather than measured. This builds the three families
the human headline set uses and scores each one the same way.

What can and cannot be built without a yeast oracle:

  GC BUCKETS           measured sequences, partitioned by GC. No oracle needed -- the labels
                       are the de Boer measurements themselves.
  CONDITION CONTRAST   the galactose-minus-glycerol difference on held-out measured
                       sequences. No oracle needed, and Q3 shows this is the quantity that
                       does not saturate.
  ACTIVITY STRATA      held-out sequences in the top and bottom activity deciles, the yeast
                       analogue of sub_high/sub_low.
  PERTURBATIONS        NOT BUILDABLE HERE. An evoaug-style set is GENERATED -- substitutions,
                       insertions, inversions applied to a parent -- so its labels have to
                       come from an oracle, and no yeast oracle checkpoint exists on disk
                       (ya130/131/133/134 wrote metrics, never weights). Reported as blocked
                       rather than approximated, because a perturbation set scored by a model
                       we do not have is not a measurement.

The models being discriminated are the yl147 ladder cells: two condition pairs at three sizes.
That is a modest spread of "strategies", so the numbers here say which sets separate TRAINING
SETS that differ in size and pair. A composition grid would be the stronger test and does not
exist for yeast yet.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

BASES = {"A": 0, "C": 1, "G": 2, "T": 3}


def onehot(seqs: list[str], width: int) -> np.ndarray:
    x = np.zeros((len(seqs), 4, width), np.float32)
    for i, s in enumerate(seqs):
        for j, c in enumerate(s[:width]):
            k = BASES.get(c)
            if k is not None:
                x[i, k, j] = 1.0
    return x


def gc(seqs: list[str]) -> np.ndarray:
    return np.array([(s.count("G") + s.count("C")) / max(1, len(s)) for s in seqs], np.float32)


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 8 or a[m].std() == 0 or b[m].std() == 0:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


class Net(nn.Module):
    """The ladder's scratch model, so a panel number is comparable with the ladder's."""

    def __init__(self, width: int = 80):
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
            nn.Flatten(), nn.Linear(64 * width, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, 2)
        )

    def forward(self, x):
        return self.h(self.b(x))


def load_pair(path: Path, n: int, seed: int = 0):
    seqs, a, b = [], [], []
    with open(path) as fh:
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) < 3:
                continue
            try:
                va, vb = float(p[1]), float(p[2])
            except ValueError:
                continue
            seqs.append(p[0])
            a.append(va)
            b.append(vb)
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(seqs))
    te = idx[:50_000]
    tr = idx[50_000 : 50_000 + n]
    g = lambda ix: ([seqs[i] for i in ix], a[ix], b[ix])  # noqa: E731
    return g(tr), g(te)


def eval_sets(seqs: list[str], A: np.ndarray, B: np.ndarray) -> dict:
    """The families the human headline set uses, built from measured sequences only."""
    g, mean = gc(seqs), (A + B) / 2.0
    out = {}
    # GC buckets: the yeast analogue of gc_sweep, which on human turned out to be noise.
    # Quartiles rather than a fine sweep, so each bucket keeps enough sequences to be stable.
    qs = np.quantile(g, [0.25, 0.5, 0.75])
    for name, m in (
        ("gc_q1_low", g <= qs[0]),
        ("gc_q2", (g > qs[0]) & (g <= qs[1])),
        ("gc_q3", (g > qs[1]) & (g <= qs[2])),
        ("gc_q4_high", g > qs[2]),
    ):
        out[name] = np.where(m)[0]
    # Activity strata: the analogue of sub_high / sub_low.
    lo, hi = np.quantile(mean, [0.1, 0.9])
    out["activity_low"] = np.where(mean <= lo)[0]
    out["activity_high"] = np.where(mean >= hi)[0]
    # The whole held-out set, as the yeast "held-out genomic".
    out["held_out_all"] = np.arange(len(seqs))
    # Sequences whose two conditions disagree most: where a condition-specific model must
    # actually be condition-specific rather than predicting one number twice.
    d = np.abs(A - B)
    out["condition_divergent"] = np.where(d >= np.quantile(d, 0.9))[0]
    return out


def score(net, X, A, B, sets: dict, dev) -> dict:
    net.eval()
    P = []
    with torch.no_grad():
        for s in range(0, len(X), 2048):
            P.append(net(torch.from_numpy(X[s : s + 2048]).to(dev)).cpu().numpy())
    P = np.concatenate(P)
    pa, pb = P[:, 0], P[:, 1]
    row = {}
    for name, ix in sets.items():
        if len(ix) < 64:
            continue
        # Level accuracy on condition A, and the CONTRAST, which Q3 shows is the quantity
        # that keeps improving with data.
        row[f"{name}|level"] = pearson(pa[ix], A[ix])
        row[f"{name}|contrast"] = pearson(pa[ix] - pb[ix], A[ix] - B[ix])
    return row


def train(tr, width, epochs, dev, seed):
    torch.manual_seed(seed)
    seqs, A, B = tr
    X = torch.from_numpy(onehot(seqs, width))
    Y = torch.from_numpy(np.stack([A, B], 1))
    net = Net(width).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=0.01)
    sch = torch.optim.lr_scheduler.OneCycleLR(
        opt, 2e-3, total_steps=max(1, epochs * ((len(X) + 1023) // 1024))
    )
    lossf = nn.MSELoss()
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(X))
        for s in range(0, len(X), 1024):
            ix = perm[s : s + 1024]
            opt.zero_grad()
            loss = lossf(net(X[ix].to(dev)), Y[ix].to(dev))
            loss.backward()
            opt.step()
            sch.step()
    return net


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair-file", required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--width", type=int, default=80)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tr, te = load_pair(Path(a.pair_file), a.n, seed=0)
    net = train(tr, a.width, a.epochs, dev, a.seed)
    seqs, A, B = te
    sets = eval_sets(seqs, A, B)
    row = score(net, onehot(seqs, a.width), A, B, sets, dev)
    row["_n_train"] = a.n
    row["_pair"] = Path(a.pair_file).stem
    row["_seed"] = a.seed
    row["_set_sizes"] = {k: int(len(v)) for k, v in sets.items()}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(row, indent=1))
    print(f"{a.out}: {len([k for k in row if '|' in k])} endpoints")
    for k in sorted(k for k in row if "|" in k):
        print(f"  {k:<34}{row[k]:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
