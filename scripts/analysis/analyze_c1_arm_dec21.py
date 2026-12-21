"""Score the c1 recipe-control arm against the two stacks it has to be read between.

WHY: the arm only answers its question next to its own references, on the same test rows
and the same stack rule -- the loop's 273-model stack (what the search actually delivers)
and the tuned-LegNet 9-seed stack (what it has to beat). Reported per architecture so a
single design that moves is not hidden inside a mean, and on both label scales so the row
drops straight into the A1 and A2 tables.
"""

from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from glob import glob

import numpy as np

sys.path.insert(0, "/grid/wsbs/home_norepl/christen/ALBench-S2F")
from albench.ensemble.stack import fit_elasticnet_stack  # noqa: E402

EVAL = "/grid/koo/home/christen/nov25_extra/eval_multicell"
AR129 = "/grid/koo/home/christen/nov25_extra/outputs/ar129"
PB89 = "/grid/koo/home/christen/nov25_extra/outputs/pb89"
C1 = "/grid/koo/home/christen/nov25_extra/outputs/c1_top8_tuned"

gen = np.load(f"{EVAL}/genomic_oracle.multicell.npz", allow_pickle=True)
val = np.load(f"{EVAL}/val_V0.multicell.npz", allow_pickle=True)
Y_OR = np.asarray(gen["k562_label"], float)
Y_TRUE = np.asarray(gen["true_label"], float)
Y_VAL = np.asarray(val["k562_label"], float)


def r(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[m], b[m])[0, 1])


def collect(pattern):
    out = []
    for npz in sorted(glob(pattern)):
        mp = npz[:-4] + "_meta.json"
        if not os.path.exists(mp):
            continue
        z = np.load(npz, allow_pickle=True)
        if "test_pred_genomic" not in z.files or "val_pred" not in z.files:
            continue
        tp, vp = np.asarray(z["test_pred_genomic"], float), np.asarray(z["val_pred"], float)
        if tp.shape != Y_OR.shape or vp.shape != Y_VAL.shape or not np.isfinite(tp).all():
            continue
        out.append((tp, vp, json.load(open(mp))))
    return out


def stack(recs):
    _, s = fit_elasticnet_stack(
        np.stack([x[1] for x in recs]), Y_VAL, np.stack([x[0] for x in recs])
    )
    return s


c1 = collect(f"{C1}/c1_a*_s*.npz")
print(f"c1 models on disk: {len(c1)} of 24")
for f in sorted(glob(f"{C1}/*_FAILED.json")):
    print("  FAILED:", os.path.basename(f), json.load(open(f)))

sel = json.load(open(f"{C1}/selection.json")) if os.path.exists(f"{C1}/selection.json") else []
by = defaultdict(list)
for tp, vp, m in c1:
    by[m["model_id"].split("_s")[0]].append((tp, vp, m))

print(
    f"\n{'arch':10s} {'n':>2s} {'orig val':>9s} {'orig test':>9s} | "
    f"{'new val':>8s} {'new test(oracle)':>17s} {'sd':>7s} {'real':>7s} | {'params':>10s} {'ep':>4s} {'min':>6s}  idea"
)
rows = []
for a in sorted(by):
    recs = by[a]
    ro = np.array([r(t, Y_OR) for t, _, _ in recs])
    rt = np.array([r(t, Y_TRUE) for t, _, _ in recs])
    rv = np.array([r(v, Y_VAL) for _, v, _ in recs])
    m0 = recs[0][2]
    so = m0["source_of"]
    rows.append((a, so, ro, rt))
    print(
        f"{a:10s} {len(recs):2d} {so['orig_val_pearson']:9.4f} {so['orig_test_oracle_pearson']:9.4f} | "
        f"{rv.mean():8.4f} {ro.mean():17.4f} {ro.std(ddof=1) if len(ro) > 1 else float('nan'):7.4f} "
        f"{rt.mean():7.4f} | {m0['n_params']:10,} {m0['epochs_trained']:4d} "
        f"{np.mean([x[2]['train_time_sec'] for x in recs]) / 60:6.1f}  {str(m0['idea'])[:46]}"
    )

if c1:
    ro = np.array([r(t, Y_OR) for t, _, _ in c1])
    rt = np.array([r(t, Y_TRUE) for t, _, _ in c1])
    s = stack(c1)
    print(
        f"\nc1 ARM (n={len(c1)}): best {ro.max():.4f} | median {np.median(ro):.4f} | "
        f"stack {r(s, Y_OR):.4f} (plain mean {r(np.stack([x[0] for x in c1]).mean(0), Y_OR):.4f})"
    )
    print(
        f"   real labels: best {rt.max():.4f} | median {np.median(rt):.4f} | stack {r(s, Y_TRUE):.4f}"
    )

loop = []
for d in sorted(glob(f"{AR129}/*_d300000")):
    loop += collect(f"{d}/*.npz")
ln = []
for p in ("pilotA", "pilotB", "pilotC"):
    ln += collect(f"{PB89}/{p}/bench38_ln_e300_wd05_300k_c20/*.npz")
print(f"\nreferences: loop n={len(loop)}  legnet n={len(ln)}")
for tag, recs in (("loop 300k", loop), ("tuned LegNet 300k", ln)):
    if not recs:
        continue
    ro = np.array([r(t, Y_OR) for t, _, _ in recs])
    s = stack(recs)
    print(f"  {tag:20s} best {ro.max():.4f} median {np.median(ro):.4f} stack {r(s, Y_OR):.4f}")
if c1 and ln:
    both = c1 + ln
    print(f"  c1 + LegNet stack   {r(stack(both), Y_OR):.4f}")
if c1 and loop:
    print(f"  c1 + loop stack     {r(stack(c1 + loop), Y_OR):.4f}")
