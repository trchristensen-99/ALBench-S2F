"""The gating comparison: a tuned-LegNet ensemble against the menu, on the same pools.

me128 compared the menu only against itself and against remembered numbers from a different
pool, which is not a comparison. Here both arms train on the same nested genomic prefix under
the same input standard, LegNet runs its full tuned schedule (e800_wd4 / e500_wd2 / e500,
none of which carry a patience key), and the menu runs with early stopping out of the way so
its schedule finishes too.

The ensemble is the number that matters. A menu exists to be stacked, and me128 showed
stacking the top five is worth up to +0.016 over the best single member while stacking all
forty is worse than the top five.
"""

from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

K = "/grid/koo/home/christen/nov25_extra"
sys.path.insert(0, f"{K}/bin")
from read_ac136 import ensemble, pearson, val_labels  # noqa: E402


def legnet(d: str):
    """bench33 writes r*_meta.json beside r*.npz holding val_pred."""
    vals, preds = [], []
    for m in sorted(glob.glob(f"{d}/**/r*_meta.json", recursive=True)):
        try:
            j = json.load(open(m))
        except Exception:
            continue
        p = m.replace("_meta.json", ".npz")
        if not os.path.exists(p) or j.get("val_pearson") is None:
            continue
        z = np.load(p, allow_pickle=True)
        if "val_pred" not in z.files:
            continue
        vals.append(float(j["val_pearson"]))
        preds.append(np.asarray(z["val_pred"], float).ravel())
    if not preds:
        return None
    P = np.stack(preds)
    y = val_labels(P.shape[1])
    order = np.argsort([-v for v in vals])
    out = {"n": len(vals), "max": max(vals)}
    for k in (5, 8):
        if k <= len(P):
            out[f"ens{k}"] = pearson(P[order][:k].mean(0), y) if y is not None else float("nan")
    return out


def main() -> int:
    print(f"{'size':<9}{'arm':<22}{'best single':>12}{'ens(5)':>9}{'ens(8/10)':>11}{'n':>5}")
    res = {}
    for D in (10_000, 30_000, 100_000):
        L = legnet(f"{K}/outputs/me132/legnet_d{D}")
        if L:
            res[(D, "legnet")] = L
            print(
                f"{D:<9}{'tuned LegNet':<22}{L['max']:>12.4f}"
                f"{L.get('ens5', float('nan')):>9.4f}{L.get('ens8', float('nan')):>11.4f}{L['n']:>5}"
            )
        d = f"{K}/outputs/me132/menu_nopatience_d{D}"
        if os.path.isdir(d):
            v5, n = ensemble(d, 5)
            v10, _ = ensemble(d, 10)
            vals = []
            for f in glob.glob(f"{d}/members/*.json"):
                try:
                    r = json.load(open(f))
                except Exception:
                    continue
                if r.get("val_r") is not None:
                    vals.append(r["val_r"])
            res[(D, "menu")] = {
                "n": n,
                "max": max(vals) if vals else float("nan"),
                "ens5": v5,
                "ens8": v10,
            }
            print(
                f"{D:<9}{'menu, no early stop':<22}{(max(vals) if vals else float('nan')):>12.4f}"
                f"{v5:>9.4f}{v10:>11.4f}{n:>5}"
            )
    print("\nensemble difference, menu minus LegNet (positive = the menu wins):")
    for D in (10_000, 30_000, 100_000):
        a, b = res.get((D, "menu")), res.get((D, "legnet"))
        if a and b and np.isfinite(a.get("ens5", np.nan)) and np.isfinite(b.get("ens5", np.nan)):
            print(f"  D={D:>7,}  ens(5) {a['ens5'] - b['ens5']:+.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
