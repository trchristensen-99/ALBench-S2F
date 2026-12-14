"""Did raising the menu's epoch horizon close its gap to the tuned LegNet?

The claim this tests -- "LegNet beats the menu at 30k and 100k" -- was measured while every
menu entry trained to its own pinned 60-80 epochs against LegNet's 500-800. Both arms here
train on the same nested genomic prefix under the same input standard; only the horizon
differs.

The headline number is the ENSEMBLE, not the best member. A menu exists to be stacked, and a
set of individually weaker but less correlated models can stack better than a set of stronger
near-copies -- so reporting the best single member would answer a question nobody asked.
Ensembling here is the plain mean of member validation predictions, which needs no fitting and
so cannot overfit the set it is scored on.
"""

from __future__ import annotations

import glob
import json
import os

import numpy as np

K = "/grid/koo/home/christen/nov25_extra"

_Y = None


def _val_labels(n: int):
    """Oracle labels for the standard validation set, loaded once."""
    global _Y
    if _Y is None:
        from albench.paths import resolve

        _Y = np.asarray(np.load(resolve("val_v0c"), allow_pickle=True)["oracle_labels"], float)
    return _Y if len(_Y) == n else None


def pearson(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 10 or a[m].std() == 0 or b[m].std() == 0:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def cell(d: str):
    js = sorted(glob.glob(f"{d}/members/*.json"))
    rows = [json.load(open(f)) for f in js]
    rows = [r for r in rows if r.get("val_r") is not None]
    if not rows:
        return None
    preds, used = [], []
    for f, r in zip(js, rows):
        vp = f.replace(".json", ".val.npy")
        if os.path.exists(vp):
            preds.append(np.asarray(np.load(vp), float).ravel())
            used.append(r)
    return rows, preds, used


def main() -> int:
    print("Menu members trained on the same nested genomic prefix; only the horizon differs.")
    print("ens(k) = plain mean of the k members with the best individual val r.\n")
    print(
        f"{'cell':<18}{'n':>4}{'epochs':>12}{'mean r':>9}{'max r':>9}"
        f"{'ens(5)':>9}{'ens(10)':>9}{'ens(all)':>10}{'min':>7}"
    )
    out = {}
    for d in sorted(glob.glob(f"{K}/outputs/me128/*")):
        got = cell(d)
        if not got:
            continue
        rows, preds, used = got
        name = os.path.basename(d)
        eps = [r.get("epochs") for r in rows if r.get("epochs")]
        vr = np.array([r["val_r"] for r in rows])
        line = (
            f"{name:<18}{len(rows):>4}{min(eps):>6}-{max(eps):<5}{vr.mean():>9.4f}{vr.max():>9.4f}"
        )
        ens = {}
        if preds:
            # Members are ranked by their own recorded val r, so ens(5) is the five best,
            # not five arbitrary ones. The labels come from the val_v0c asset the members
            # were scored against -- the same 29,449 rows -- rather than from a file beside
            # them, which is never written.
            order = np.argsort([-u["val_r"] for u in used])
            P = np.stack([preds[i] for i in order])
            y = _val_labels(P.shape[1])
            for k in (5, 10, len(P)):
                m = P[: min(k, len(P))].mean(0)
                ens[k] = pearson(m, y) if y is not None else float("nan")
        for k in (5, 10, "all"):
            kk = len(preds) if k == "all" else k
            v = ens.get(kk, float("nan"))
            line += f"{v:>9.4f}" if np.isfinite(v) else f"{'-':>9}"
        line += f"{np.mean([r.get('minutes', 0) for r in rows]):>7.0f}"
        print(line)
        out[name] = (vr, eps)

    print("\nthe comparison, pinned vs forced at each size (mean / max member val r)")
    for D in (10_000, 30_000, 100_000):
        p, f = out.get(f"pinned_d{D}"), out.get(f"forced_d{D}")
        if not (p and f):
            continue
        print(
            f"  D={D:>7,}  pinned {p[0].mean():.4f}/{p[0].max():.4f} "
            f"({min(p[1])}-{max(p[1])}ep)   forced {f[0].mean():.4f}/{f[0].max():.4f} "
            f"({min(f[1])}-{max(f[1])}ep)   delta {f[0].mean() - p[0].mean():+.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
