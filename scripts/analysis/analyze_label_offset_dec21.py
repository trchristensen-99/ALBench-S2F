"""How far apart are the two label scales we are quoting?

WHY: our students are scored against oracle_v3 ensemble labels (deterministic, no
measurement noise); CAMEO's Gosai numbers are Pearson r against the REAL measured MPRA
log2FC. Those are not the same column, and putting them side by side without the offset
makes an agentic search look better or worse than it is. genomic_oracle.multicell.npz
carries BOTH (`k562_label` = oracle, `true_label` = the measurement), so the same
prediction vector can be scored on both and the gap read off directly.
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
AR129 = "/grid/koo/home/christen/nov25_extra/outputs/ar129"
PB89 = "/grid/koo/home/christen/nov25_extra/outputs/pb89"

gen = np.load(f"{EVAL}/genomic_oracle.multicell.npz", allow_pickle=True)
val = np.load(f"{EVAL}/val_V0.multicell.npz", allow_pickle=True)
for k in ("oracle_id", "test_set_version", "relabel_note", "provenance"):
    if k in gen.files:
        print(f"{k}: {str(gen[k])[:400]}")
Y_OR = np.asarray(gen["k562_label"], float)
Y_TRUE = np.asarray(gen["true_label"], float)
Y_ENS = np.asarray(gen["k562_ens"], float)
Y_VAL = np.asarray(val["k562_label"], float)
fin = np.isfinite(Y_TRUE)
print(f"true_label finite: {fin.sum()} / {Y_TRUE.size}")
print(
    f"r(oracle k562_label, true_label) over finite rows = {np.corrcoef(Y_OR[fin], Y_TRUE[fin])[0, 1]:.4f}"
)
print(f"r(k562_ens, k562_label) = {np.corrcoef(Y_ENS, Y_OR)[0, 1]:.4f}")
print(f"source values: {np.unique(np.asarray(gen['k562_source']))[:10]}")


def r(a, b, m=None):
    a, b = np.asarray(a, float), np.asarray(b, float)
    mm = np.isfinite(a) & np.isfinite(b) if m is None else (m & np.isfinite(a) & np.isfinite(b))
    return float(np.corrcoef(a[mm], b[mm])[0, 1])


def collect(cell):
    out = []
    for npz in sorted(glob(os.path.join(cell, "*.npz"))):
        mp = npz[:-4] + "_meta.json"
        if not os.path.exists(mp):
            continue
        try:
            z = np.load(npz, allow_pickle=True)
            if "test_pred_genomic" not in z.files or "val_pred" not in z.files:
                continue
            tp, vp = np.asarray(z["test_pred_genomic"], float), np.asarray(z["val_pred"], float)
            if tp.shape != Y_OR.shape or vp.shape != Y_VAL.shape or not np.isfinite(tp).all():
                continue
            json.load(open(mp))
        except Exception:
            continue
        out.append((tp, vp))
    return out


def report(tag, recs):
    if not recs:
        print(f"{tag}: none")
        return
    tX = np.stack([t for t, _ in recs])
    vX = np.stack([v for _, v in recs])
    ro = np.array([r(t, Y_OR) for t in tX])
    rt = np.array([r(t, Y_TRUE, fin) for t in tX])
    _, stk = fit_elasticnet_stack(vX, Y_VAL, tX)
    i = int(np.argmax(ro))
    print(f"\n{tag}  n={len(recs)}")
    print(
        f"   best-on-oracle member : oracle r {ro[i]:.4f}   real-label r {rt[i]:.4f}   offset {ro[i] - rt[i]:+.4f}"
    )
    print(
        f"   median member         : oracle r {np.median(ro):.4f}   real-label r {np.median(rt):.4f}   offset {np.median(ro) - np.median(rt):+.4f}"
    )
    print(
        f"   ElasticNetCV stack    : oracle r {r(stk, Y_OR):.4f}   real-label r {r(stk, Y_TRUE, fin):.4f}   offset {r(stk, Y_OR) - r(stk, Y_TRUE, fin):+.4f}"
    )
    print(
        f"   per-member offset: med {np.median(ro - rt):+.4f}  min {np.min(ro - rt):+.4f}  max {np.max(ro - rt):+.4f}"
    )


ar = []
for d in sorted(glob(os.path.join(AR129, "*_d300000"))):
    ar += collect(d)
report("ar129 loop @300k", ar)

ln = []
for p in ("pilotA", "pilotB", "pilotC"):
    ln += collect(f"{PB89}/{p}/bench38_ln_e300_wd05_300k_c20")
report("tuned MPRA-LegNet @300k (9 seeds)", ln)
