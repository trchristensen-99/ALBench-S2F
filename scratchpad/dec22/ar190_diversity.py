"""Are the architectures these cells produced actually DIFFERENT?

Measured on predictions, not on family names. CAMEO's deposit spans nine architecture classes
whose members still correlate 0.966-0.994 on the validation set, so a structural label says
nothing about whether two models would add anything to each other in an ensemble.

Two numbers per pair, because they answer different questions:
  r_pred   correlation of the two prediction vectors. Dominated by the signal both models get
           right, so it is high for any two competent models and is the number CAMEO reports.
  r_resid  correlation of their RESIDUALS against the validation labels. This is the quantity
           that decides whether averaging them helps: two models with r_pred 0.99 but
           uncorrelated errors still ensemble well, and two with correlated errors do not.

Usage: ar190_diversity.py <dir-or-glob> [more ...]
"""

from __future__ import annotations

import glob
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np


def pear(a, b):
    f = np.isfinite(a) & np.isfinite(b)
    if f.sum() < 3:
        return float("nan")
    return float(np.corrcoef(a[f], b[f])[0, 1])


dirs: list[Path] = []
for pat in sys.argv[1:]:
    dirs += [Path(p) for p in sorted(glob.glob(pat)) if Path(p).is_dir()]
if not dirs:
    sys.exit("no cell directories matched")

models: list[dict] = []
for d in dirs:
    lab = None
    if (d / "labels.npz").exists():
        lab = np.asarray(np.load(d / "labels.npz", allow_pickle=True)["val_labels"], np.float64)
        if lab.ndim > 1:
            lab = lab[:, 0]
    for mp in sorted(d.glob("r*_arch_*.npz")):
        meta_p = mp.with_name(mp.stem + "_meta.json")
        if not meta_p.exists():
            continue
        try:
            meta = json.load(open(meta_p))
            vp = np.asarray(np.load(mp, allow_pickle=True)["val_pred"], np.float64)
        except Exception:
            continue
        if meta.get("val_pearson") is None:
            continue
        if vp.ndim > 1:
            vp = vp[:, 0]
        models.append(
            {
                "cell": d.name,
                "id": meta.get("model_id", mp.stem),
                "pred": vp,
                "lab": lab,
                "r": float(meta["val_pearson"]),
                "params": meta.get("n_params"),
                "epochs": meta.get("epochs_trained"),
                "idea": (meta.get("idea") or "")[:70],
                "trunc": bool(meta.get("truncated_by_time")),
                "batch": (meta.get("train_config") or {}).get("batch_size"),
                "opt": meta.get("optimizer_used"),
            }
        )

print(f"{len(models)} scored models across {len(dirs)} cells\n")
by_cell: dict[str, list[dict]] = {}
for m in models:
    by_cell.setdefault(m["cell"], []).append(m)
for c, ms in sorted(by_cell.items()):
    rs = sorted(m["r"] for m in ms)
    ep = [m["epochs"] for m in ms if m["epochs"]]
    pr = [m["params"] for m in ms if m["params"]]
    print(
        f"{c:34s} n={len(ms):3d}  val_r max {rs[-1]:.4f} med {rs[len(rs) // 2]:.4f}  "
        f"epochs {min(ep, default=0)}-{max(ep, default=0)}  "
        f"params {min(pr, default=0) / 1e6:.2f}-{max(pr, default=0) / 1e6:.2f}M  "
        f"truncated {sum(m['trunc'] for m in ms)}"
    )

if len(models) < 2:
    sys.exit("\nnot enough models to correlate yet")

n = len(models)
same_len = len({len(m["pred"]) for m in models}) == 1
if not same_len:
    print("\nWARNING: cells have different validation lengths; pairs are compared within a length")

rows = []
for a, b in combinations(range(n), 2):
    A, B = models[a], models[b]
    if len(A["pred"]) != len(B["pred"]):
        continue
    rp = pear(A["pred"], B["pred"])
    rr = float("nan")
    if A["lab"] is not None and B["lab"] is not None and len(A["lab"]) == len(A["pred"]):
        rr = pear(A["pred"] - A["lab"], B["pred"] - B["lab"])
    rows.append((A["cell"], A["id"], B["cell"], B["id"], rp, rr))

rp = np.array([r[4] for r in rows])
rr = np.array([r[5] for r in rows])
within = np.array([r[0] == r[2] for r in rows])


def q(v, m):
    v = v[m & np.isfinite(v)]
    if not len(v):
        return "  n/a"
    return f"n={len(v):5d}  mean {v.mean():.4f}  median {np.median(v):.4f}  min {v.min():.4f}  max {v.max():.4f}"


print("\nPAIRWISE PREDICTION CORRELATION on the validation set")
print("  all pairs        ", q(rp, np.ones_like(within)))
print("  same cell        ", q(rp, within))
print("  different cells  ", q(rp, ~within))
print("\nPAIRWISE RESIDUAL CORRELATION (what decides whether averaging them helps)")
print("  all pairs        ", q(rr, np.ones_like(within)))
print("  same cell        ", q(rr, within))
print("  different cells  ", q(rr, ~within))

cells = sorted(by_cell)
if len(cells) > 1:
    print("\nmean residual correlation, cell x cell")
    print("      " + " ".join(f"{c[:8]:>9s}" for c in cells))
    for c1 in cells:
        line = f"{c1[:5]:>5s} "
        for c2 in cells:
            v = [
                r[5]
                for r in rows
                if {r[0], r[2]} == {c1, c2} and (c1 != c2 or r[0] == r[2]) and np.isfinite(r[5])
            ]
            line += f" {np.mean(v):8.3f}" if v else "      n/a"
        print(line)

ok = [r for r in rows if np.isfinite(r[5])]
ok.sort(key=lambda r: r[5])
print("\nmost complementary pairs (lowest residual correlation)")
for c1, i1, c2, i2, a, b in ok[:8]:
    print(f"  {b:+.3f} resid, {a:.4f} pred   {c1}/{i1}  x  {c2}/{i2}")
