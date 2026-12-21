"""Tuned MPRA-LegNet at 10k/30k/100k, on both label scales.

WHY separate: in me132 the seeds sit one directory deeper than in pb89
(outputs/me132/legnet_dD/<bench cell>/), so the 300k collector found nothing there and
the size ladder came back empty. Same scoring as analyze_three_way_dec21.py.
"""

from __future__ import annotations

import json
import os
import sys
from glob import glob

import numpy as np

sys.path.insert(0, "/grid/wsbs/home_norepl/christen/ALBench-S2F")
from albench.ensemble.stack import fit_elasticnet_stack  # noqa: E402

EVAL = "/grid/koo/home/christen/nov25_extra/eval_multicell"
ME132 = "/grid/koo/home/christen/nov25_extra/outputs/me132"
gen = np.load(f"{EVAL}/genomic_oracle.multicell.npz", allow_pickle=True)
val = np.load(f"{EVAL}/val_V0.multicell.npz", allow_pickle=True)
Y_OR = np.asarray(gen["k562_label"], float)
Y_TRUE = np.asarray(gen["true_label"], float)
Y_VAL = np.asarray(val["k562_label"], float)


def r(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[m], b[m])[0, 1])


for lab, d in (("10k", "legnet_d10000"), ("30k", "legnet_d30000"), ("100k", "legnet_d100000")):
    recs = []
    for npz in sorted(glob(os.path.join(ME132, d, "*", "*.npz"))):
        mp = npz[:-4] + "_meta.json"
        if not os.path.exists(mp):
            continue
        z = np.load(npz, allow_pickle=True)
        if "test_pred_genomic" not in z.files or "val_pred" not in z.files:
            continue
        tp, vp = np.asarray(z["test_pred_genomic"], float), np.asarray(z["val_pred"], float)
        if tp.shape != Y_OR.shape or vp.shape != Y_VAL.shape:
            continue
        m = json.load(open(mp))
        recs.append((tp, vp, m))
    if not recs:
        print(f"{lab}: none found under {os.path.join(ME132, d)}")
        continue
    tX = np.stack([x[0] for x in recs])
    vX = np.stack([x[1] for x in recs])
    ro = np.array([r(t, Y_OR) for t in tX])
    rt = np.array([r(t, Y_TRUE) for t in tX])
    rv = np.array([r(v, Y_VAL) for v in vX])
    _, stk = fit_elasticnet_stack(vX, Y_VAL, tX)
    i = int(np.argmax(rv))
    p = [x[2].get("n_params") for x in recs]
    e = [x[2].get("epochs_trained") for x in recs]
    mn = [(x[2].get("train_time_sec") or 0) / 60 for x in recs]
    print(
        f"\n{lab}: n={len(recs)}  cell={os.path.basename(os.path.dirname(glob(os.path.join(ME132, d, '*', '*.npz'))[0]))}"
    )
    print(
        f"   oracle r: best {ro.max():.4f} | val-sel {ro[i]:.4f} | median {np.median(ro):.4f} | stack {r(stk, Y_OR):.4f}"
    )
    print(
        f"   real   r: best {rt.max():.4f} | val-sel {rt[i]:.4f} | median {np.median(rt):.4f} | stack {r(stk, Y_TRUE):.4f}"
    )
    print(
        f"   params {np.median([x for x in p if x]):,.0f}  epochs {np.median([x for x in e if x]) if any(e) else 'n/a'}  minutes med {np.median(mn):.1f}"
    )
