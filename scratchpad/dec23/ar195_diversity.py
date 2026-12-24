"""Are these architectures actually DIFFERENT, and does changing the loop beat re-running it?

Measured on predictions, not on family names. CAMEO's deposit spans nine architecture classes
whose members still correlate 0.966-0.994 on the validation set, so a structural label says
nothing about whether two models would add anything to each other in an ensemble.

Two numbers per pair, because they answer different questions:
  r_pred   correlation of the two prediction vectors. Dominated by the signal both models get
           right, so it is high for any two competent models. This is the number CAMEO reports
           and it is nearly useless for choosing an ensemble.
  r_resid  correlation of their RESIDUALS against the validation labels. This decides whether
           averaging them helps: two models with r_pred 0.99 but uncorrelated errors still
           ensemble well, and two with correlated errors do not.

THE COMPARISON THAT MATTERS is SAME-CELL against DIFFERENT-CELL residual correlation. The
previous wave returned 0.7132 within a cell against 0.7064 between cells -- re-running one
cell bought as much diversity as changing the loop -- so a between-cell number means nothing
until it is read against the within-cell one from REPLICATE cells of the same shape. The
w1x8_rep2 and w8x1_rep2 cells exist for exactly that denominator.

For a two-output run the residuals are reported per condition AND on the between-condition
DIFFERENCE, which is the harder quantity: models that collapse to predicting one number and
copying it look identical there whatever they look like per column.

Usage: ar195_diversity.py <dir-or-glob> [more ...]
"""

from __future__ import annotations

import glob
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np


def pear(a, b) -> float:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    f = np.isfinite(a) & np.isfinite(b)
    if f.sum() < 3 or a[f].std() == 0 or b[f].std() == 0:
        return float("nan")
    return float(np.corrcoef(a[f], b[f])[0, 1])


# A QUALITY FLOOR, because residual decorrelation is not the same thing as complementarity.
# An unconverged or simply bad model has large, idiosyncratic residuals and will correlate
# weakly with everything -- it looks maximally complementary and adds nothing to an ensemble
# but noise. The repo has already paid for this lesson once ("stop rewarding models for being
# wrong differently"). Passing --min_r restricts the comparison to models that are actually
# competent, and the headline should be read at a floor, not over everything.
MIN_R = 0.0
argv = [a for a in sys.argv[1:]]
if "--min_r" in argv:
    k = argv.index("--min_r")
    MIN_R = float(argv[k + 1])
    del argv[k : k + 2]

dirs: list[Path] = []
for pat in argv:
    dirs += [Path(p) for p in sorted(glob.glob(pat)) if Path(p).is_dir()]
if not dirs:
    sys.exit("no cell directories matched")

models: list[dict] = []
for d in dirs:
    lab = None
    if (d / "labels.npz").exists():
        lab = np.asarray(np.load(d / "labels.npz", allow_pickle=True)["val_labels"], np.float64)
        if lab.ndim == 1:
            lab = lab[:, None]
    for mp in sorted(d.glob("r*_arch_*.npz")):
        meta_p = mp.with_name(mp.stem + "_meta.json")
        if not meta_p.exists():
            continue
        try:
            meta = json.load(open(meta_p))
            vp = np.asarray(np.load(mp, allow_pickle=True)["val_pred"], np.float64)
        except Exception:
            continue
        if meta.get("val_pearson") is None or float(meta["val_pearson"]) < MIN_R:
            continue
        if vp.ndim == 1:
            vp = vp[:, None]
        models.append(
            {
                "cell": d.name,
                "id": meta.get("model_id", mp.stem),
                "task": meta.get("task"),
                "pred": vp,
                "lab": lab,
                "r": float(meta["val_pearson"]),
                "params": meta.get("n_params"),
                "epochs": meta.get("epochs_trained"),
                "trunc": bool(meta.get("truncated_by_time")),
                "batch": (meta.get("train_config") or {}).get("batch_size"),
            }
        )

print(f"{len(models)} scored models across {len(dirs)} cells (val_r floor {MIN_R:.4f})\n")
by_cell: dict[str, list[dict]] = {}
for m in models:
    by_cell.setdefault(m["cell"], []).append(m)
for c, ms in sorted(by_cell.items()):
    rs = sorted(m["r"] for m in ms)
    ep = [m["epochs"] for m in ms if m["epochs"]]
    pr = [m["params"] for m in ms if m["params"]]
    bs = [m["batch"] for m in ms if m["batch"]]
    print(
        f"{c:36s} n={len(ms):3d}  val_r max {rs[-1]:.4f} med {rs[len(rs) // 2]:.4f}  "
        f"epochs {min(ep, default=0)}-{max(ep, default=0)}  "
        f"params {min(pr, default=0) / 1e6:.2f}-{max(pr, default=0) / 1e6:.2f}M  "
        f"batch {min(bs, default=0)}-{max(bs, default=0)}  truncated {sum(m['trunc'] for m in ms)}"
    )

if len(models) < 2:
    sys.exit("\nnot enough scored models to correlate yet")

ncol = max(m["pred"].shape[1] for m in models)
# Column 0 is what the single-condition eval panel scores -- K562 in human, glucose in yeast
# -- and column 1 is the second condition. The names come off the cells' own `task`, because
# a yeast cell labelled "K562" in a report is a different reading of the same number.
_tasks = {m.get("task") for m in models} - {None}
_cond = ("glucose", "glycerol") if _tasks == {"yeast"} else ("K562", "HepG2")
views: list[tuple[str, object]] = [(f"col0_{_cond[0]}", 0)]
if ncol > 1:
    views += [(f"col1_{_cond[1]}", 1), ("difference", "d")]


def take(arr, v):
    if v == "d":
        return arr[:, 0] - arr[:, 1] if arr.shape[1] > 1 else np.full(len(arr), np.nan)
    return arr[:, v] if arr.shape[1] > v else np.full(len(arr), np.nan)


def q(v, m) -> str:
    v = np.asarray(v)[m & np.isfinite(np.asarray(v))]
    if not len(v):
        return "  n/a"
    return (
        f"n={len(v):5d}  mean {v.mean():.4f}  median {np.median(v):.4f}  "
        f"min {v.min():.4f}  max {v.max():.4f}"
    )


all_rows: dict[str, list] = {}
for vname, v in views:
    rows = []
    for a, b in combinations(range(len(models)), 2):
        A, B = models[a], models[b]
        if A["pred"].shape[0] != B["pred"].shape[0]:
            continue  # different validation sets are not comparable
        pa, pb = take(A["pred"], v), take(B["pred"], v)
        rp = pear(pa, pb)
        rr = float("nan")
        if A["lab"] is not None and B["lab"] is not None and len(A["lab"]) == len(pa):
            la, lb = take(A["lab"], v), take(B["lab"], v)
            rr = pear(pa - la, pb - lb)
        rows.append((A["cell"], A["id"], B["cell"], B["id"], rp, rr))
    all_rows[vname] = rows
    if not rows:
        continue
    rp = np.array([r[4] for r in rows])
    rr = np.array([r[5] for r in rows])
    within = np.array([r[0] == r[2] for r in rows])
    print(f"\n=== {vname} ===")
    print("PAIRWISE PREDICTION CORRELATION")
    print("  same cell        ", q(rp, within))
    print("  different cells  ", q(rp, ~within))
    print("PAIRWISE RESIDUAL CORRELATION (what decides whether averaging them helps)")
    print("  same cell        ", q(rr, within))
    print("  different cells  ", q(rr, ~within))
    fw, fb = rr[within & np.isfinite(rr)], rr[~within & np.isfinite(rr)]
    if len(fw) and len(fb):
        # The headline. A negative delta means changing the loop buys diversity that
        # re-running one cell does not; the previous wave's delta was +0.0068, i.e. nothing.
        print(
            f"  >> between - within = {fb.mean() - fw.mean():+.4f}  "
            "(<0 means changing the loop beats re-running it)"
        )

rows = all_rows[views[0][0]]
cells = sorted(by_cell)
if len(cells) > 1 and rows:
    print("\nmean residual correlation (col0), cell x cell -- lower is more complementary")
    w = max(12, min(22, max(len(c) for c in cells) + 1))
    print(" " * w + "".join(f"{c[:9]:>10s}" for c in cells))
    for c1 in cells:
        line = f"{c1[: w - 1]:<{w}s}"
        for c2 in cells:
            v = [r[5] for r in rows if {r[0], r[2]} == {c1, c2} and np.isfinite(r[5])]
            line += f"{np.mean(v):10.3f}" if v else "       n/a"
        print(line)

ok = [r for r in rows if np.isfinite(r[5])]
ok.sort(key=lambda r: r[5])
print("\nmost complementary pairs (lowest residual correlation, col0)")
for c1, i1, c2, i2, a, b in ok[:10]:
    print(f"  {b:+.3f} resid, {a:.4f} pred   {c1}/{i1}  x  {c2}/{i2}")
