"""What is one more oracle member worth in yeast, measured against the real DREAM labels.

Why this exists. The human joint-vs-separate decision turns almost entirely on one quantity:
how much accuracy a cell loses when its ensemble is halved to pay for the second cell. On the
human side that can only be measured against a held-out FOLD, because there is no HepG2
measurement to score against. Yeast is the one place in this project where the same curve can
be drawn against MEASURED expression: outputs/yeast_prod/dream_eval_pred.npz keeps per_fold
(10, 71103) predictions on the 71,103-row DREAM test set alongside the true labels.

So this is not the joint-vs-separate experiment for yeast -- the DREAM corpus has a single
target, so there is no second output to compare against, and the pair experiment lives on the
de Boer / Vaishnav condition pairs instead. It is the calibration that tells us whether the
member-count lever the human decision rests on is large or small when truth is known.

Reported per DREAM eval class, because the human conclusions differ by endpoint and there is no
reason to assume yeast is kinder.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3 or a[m].std() == 0 or b[m].std() == 0:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def curve(P: np.ndarray, y: np.ndarray, sizes, rng, draws: int) -> dict:
    """r against MEASURED labels for an ensemble of M of the available members."""
    n_members = P.shape[0]
    out = {}
    for M in sizes:
        if M > n_members:
            continue
        rs = []
        for _ in range(draws):
            S = rng.choice(n_members, size=M, replace=False)
            rs.append(pearson(P[S].mean(0), y))
        out[str(M)] = float(np.mean(rs))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default="outputs/yeast_prod/dream_eval_pred.npz")
    ap.add_argument("--classes", default="data/yeast/eval_classes_v2.npz")
    ap.add_argument("--draws", type=int, default=60)
    ap.add_argument("--seed", type=int, default=172)
    ap.add_argument("--out", default="outputs/mc172_yeast_members.json")
    a = ap.parse_args()

    d = np.load(a.pred, allow_pickle=True)
    if "per_fold" not in d.files:
        raise SystemExit(f"{a.pred} has no per_fold array; keys={d.files}")
    P = np.asarray(d["per_fold"], np.float64)
    y = np.asarray(d["labels"], np.float64)
    print(f"per_fold {P.shape}, labels {y.shape}")
    rng = np.random.default_rng(a.seed)
    sizes = [1, 2, 3, 5, 10]

    rows = [{"class": "ALL", "n": int(len(y)), **curve(P, y, sizes, rng, a.draws)}]
    cz = np.load(a.classes, allow_pickle=True)
    for k in sorted(x for x in cz.files if x.startswith("cls_")):
        ix = np.asarray(cz[k], np.int64)
        if ix.size < 50:
            continue
        rows.append(
            {"class": k[4:], "n": int(ix.size), **curve(P[:, ix], y[ix], sizes, rng, a.draws)}
        )

    hdr = (
        f"{'class':22s} {'n':>7s} "
        + " ".join(f"{'M=' + str(m):>8s}" for m in sizes)
        + "   M10-M5  M5-M1"
    )
    print(hdr)
    for r in rows:
        vals = " ".join(f"{r.get(str(m), float('nan')):8.4f}" for m in sizes)
        g_hi = r.get("10", float("nan")) - r.get("5", float("nan"))
        g_lo = r.get("5", float("nan")) - r.get("1", float("nan"))
        print(f"{r['class']:22s} {r['n']:7d} {vals}  {g_hi:+.4f} {g_lo:+.4f}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rows, indent=1))
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
