"""How much of the de Boer condition data do we actually need?

6.6 million sequences are measured in both galactose and glycerol. Training on all of them is
expensive, and the question that decides whether that expense is worth paying is where
accuracy stops improving. This fits the same architecture at a ladder of training-set sizes
and reports the curve.

It also decides something about the AlphaGenome plan. A pretrained encoder earns its keep in
the data-poor regime; if a scratch model saturates at a million sequences, there is little
headroom for transfer to recover and the fine-tune is answering a question nobody asked. So
this runs first, deliberately.

Two things it is careful about:

*The held-out set is fixed across every rung.* Otherwise a bigger training set is also a
different test set and the curve measures both at once.

*The pair is held out together.* These sequences are measured in two conditions, and the
interesting target is the DIFFERENCE. A sequence in training for galactose and in test for
glycerol would leak the thing being predicted.

    python yeast_ladder.py --pair GalGly --n 100000 --out OUT.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

BASES = {"A": 0, "C": 1, "G": 2, "T": 3}


def onehot(seqs: list[str], width: int) -> np.ndarray:
    x = np.zeros((len(seqs), 4, width), np.float32)
    for i, s in enumerate(seqs):
        s = s[:width]
        for j, c in enumerate(s):
            k = BASES.get(c)
            if k is not None:
                x[i, k, j] = 1.0
    return x


def load_pair(path: Path, n: int, seed: int = 0):
    """Rows of `sequence<TAB>exprA<TAB>exprB`, subsampled without replacement."""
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
    # The test split is drawn FIRST and is identical at every rung, so the curve varies only
    # in how much was trained on.
    te = idx[:50_000]
    tr = idx[50_000 : 50_000 + n]
    g = lambda ix: ([seqs[i] for i in ix], a[ix], b[ix])  # noqa: E731
    return g(tr), g(te)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair-file", required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--width", type=int, default=112)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import torch
    from torch import nn

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    (trs, tra, trb), (tes, tea, teb) = load_pair(Path(a.pair_file), a.n)
    print(f"train {len(trs):,} | test {len(tes):,} | device {dev}", flush=True)

    xtr = torch.from_numpy(onehot(trs, a.width))
    xte = torch.from_numpy(onehot(tes, a.width)).to(dev)
    # Two conditions plus their difference, mirroring the plus_diff result in human: training
    # against the difference helped r(delta) on every corpus while leaving per-cell r alone.
    ytr = torch.from_numpy(np.stack([tra, trb, tra - trb], 1))
    yte = np.stack([tea, teb, tea - teb], 1)

    net = nn.Sequential(
        nn.Conv1d(4, 128, 11, padding=5),
        nn.BatchNorm1d(128),
        nn.SiLU(),
        nn.Conv1d(128, 128, 7, padding=3),
        nn.BatchNorm1d(128),
        nn.SiLU(),
        nn.MaxPool1d(2),
        nn.Conv1d(128, 160, 5, padding=2),
        nn.BatchNorm1d(160),
        nn.SiLU(),
        nn.MaxPool1d(2),
        nn.Conv1d(160, 192, 3, padding=1),
        nn.BatchNorm1d(192),
        nn.SiLU(),
        nn.AdaptiveAvgPool1d(1),
        nn.Flatten(),
        nn.Linear(192, 128),
        nn.SiLU(),
        nn.Linear(128, 3),
    ).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2)
    steps = a.epochs * max(1, len(xtr) // 512)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=steps)
    lossf = nn.MSELoss()

    t0 = time.time()
    done = 0
    for ep in range(a.epochs):
        net.train()
        perm = torch.randperm(len(xtr))
        for s in range(0, len(xtr) - 511, 512):
            ix = perm[s : s + 512]
            opt.zero_grad()
            out = net(xtr[ix].to(dev))
            loss = lossf(out, ytr[ix].to(dev))
            loss.backward()
            opt.step()
            if done < steps - 1:
                sched.step()
                done += 1
        if ep % 10 == 0 or ep == a.epochs - 1:
            net.eval()
            with torch.no_grad():
                p = (
                    torch.cat([net(xte[i : i + 4096]) for i in range(0, len(xte), 4096)])
                    .cpu()
                    .numpy()
                )
            r = [float(np.corrcoef(p[:, k], yte[:, k])[0, 1]) for k in range(3)]
            print(
                f"  epoch {ep:>3}  r_A={r[0]:.4f} r_B={r[1]:.4f} r_diff={r[2]:.4f}"
                f"  ({(time.time() - t0) / 60:.1f} min)",
                flush=True,
            )

    res = {
        "n_train": len(trs),
        "n_test": len(tes),
        "epochs": a.epochs,
        "r_A": r[0],
        "r_B": r[1],
        "r_diff": r[2],
        "minutes": (time.time() - t0) / 60,
    }
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(f"-> {a.out}: {res}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
