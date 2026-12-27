"""Does the time cap actually explain `corr(params, val_r) ~ 0` in ar195? Ask for free first.

The confound, as stated: 55% of 681 models are `truncated_by_time`, corr(params, truncated) =
+0.44, corr(params, val_r) ~ 0. So "capacity does not buy accuracy" might be an artefact --
the big models are the censored ones, and censoring drags their scores down.

The expensive test is to retrain them uncapped. It does not fit: one ar195 model is 9.8 h on a
V100 at D=600k, so a 30-model sample is 300-600 GPU-h against a 150 GPU-h budget. The
per-epoch history that would bound the cost for free is not on disk either -- 0 of 682 metas
kept one.

What IS on disk is how far each run got: `epochs_trained` against `epochs_requested`. Two free
tests follow.

  T1 HOW HARD DID THE CAP ACTUALLY BITE? A run cut at 139 of 160 epochs lost its last 13%; one
     cut at 5 of 300 is a different object entirely. The distribution of that ratio among
     truncated runs says which kind of truncation this wave has, and the handoff's §1.5 quotes
     "5-112 epochs of a requested 300" from an earlier arm, so both kinds exist here.

  T2 THE CENSORING-FREE VERSION OF THE CLAIM. Recompute corr(params, val_r) using ONLY runs the
     clock never touched. If it is still ~0, the capacity claim does not depend on the censored
     runs and the confound is answered without a GPU. If it turns positive, it does, and the
     retraining has to be bought -- at which point this script has told us exactly which models
     to buy, which is the stratified sample it writes out.

This is the measurement-before-purchase rule in AGENTS.md applied to our own experiment design.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--human", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    rows = []
    for p in Path(a.human).rglob("*_meta.json"):
        try:
            m = json.load(open(p))
        except Exception:
            continue
        if not isinstance(m, dict) or m.get("val_pearson") is None:
            continue
        rows.append(
            {
                "params": int(m.get("n_params") or 0),
                "val_r": float(m["val_pearson"]),
                "trunc": bool(m.get("truncated_by_time")),
                "stop": m.get("stop_reason"),
                "ep": int(m.get("epochs_trained") or m.get("epochs_run") or 0),
                "req": int(m.get("epochs_requested") or 0),
                "D": int(m.get("D") or m.get("n_train") or 0),
                "gpu": str(m.get("gpu", "?")),
                "cell": p.parent.name,
                "model_id": m.get("model_id"),
            }
        )
    print(f"{len(rows):,} ar195 metas with a validation score")
    P = np.array([r["params"] for r in rows], float)
    V = np.array([r["val_r"] for r in rows], float)
    T = np.array([r["trunc"] for r in rows], float)
    E = np.array([r["ep"] for r in rows], float)
    R = np.array([r["req"] for r in rows], float)
    ok = np.isfinite(P) & np.isfinite(V) & (P > 0)

    print("\n=== stop_reason, the one vocabulary (run_status.py) ===")
    from collections import Counter

    for k, n in Counter(r["stop"] for r in rows).most_common():
        print(f"  {str(k):>14} {n:>5}  {100 * n / len(rows):>5.1f}%")

    print("\n=== T1: how hard did the cap bite? epochs_trained / epochs_requested ===")
    has = ok & (R > 0)
    frac = np.where(has, E / np.maximum(R, 1), np.nan)
    tr, cv = has & (T > 0), has & (T == 0)
    for lab, sel in (("truncated", tr), ("not truncated", cv)):
        f = frac[sel]
        if not len(f):
            continue
        print(
            f"  {lab:>14} n={sel.sum():>4}  p10 {np.percentile(f, 10):.2f}  p50 "
            f"{np.percentile(f, 50):.2f}  p90 {np.percentile(f, 90):.2f}"
        )
    if tr.sum():
        for thr in (0.25, 0.5, 0.8, 0.9):
            print(
                f"    truncated runs that got < {thr:.0%} of their epochs: "
                f"{100 * (frac[tr] < thr).mean():.1f}%"
            )

    print("\n=== T2: the capacity claim with the censored runs removed ===")
    print(f"  corr(params, truncated)        = {np.corrcoef(P[ok], T[ok])[0, 1]:+.3f}")
    print(
        f"  corr(params, val_r)  ALL runs  = {np.corrcoef(P[ok], V[ok])[0, 1]:+.3f}  (n={ok.sum()})"
    )
    out = {
        "n": int(ok.sum()),
        "corr_params_trunc": float(np.corrcoef(P[ok], T[ok])[0, 1]),
        "corr_params_valr_all": float(np.corrcoef(P[ok], V[ok])[0, 1]),
    }
    unc = ok & (T == 0)
    if unc.sum() > 20:
        c = float(np.corrcoef(P[unc], V[unc])[0, 1])
        print(f"  corr(params, val_r)  UNCENSORED = {c:+.3f}  (n={unc.sum()})")
        out["corr_params_valr_uncensored"] = c
        out["n_uncensored"] = int(unc.sum())
        print(
            "\n  If these two agree, the capacity conclusion is not a censoring artefact and\n"
            "  no GPU is owed. If the uncensored number is materially MORE positive, it is,\n"
            "  and the sample below is what to retrain."
        )
    # the same, within D, so a size effect cannot masquerade as a capacity one
    print("\n  by training size (censored runs removed):")
    print(f"  {'D':>9} {'n':>5} {'corr(params,val_r)':>20} {'%truncated overall':>20}")
    for D in sorted({r["D"] for r in rows}):
        s = unc & (np.array([r["D"] for r in rows]) == D)
        sall = ok & (np.array([r["D"] for r in rows]) == D)
        if s.sum() > 20:
            print(
                f"  {D:>9,} {s.sum():>5} {np.corrcoef(P[s], V[s])[0, 1]:>20.3f} "
                f"{100 * T[sall].mean():>19.1f}%"
            )

    # the stratified sample to retrain, IF T2 says it is owed
    print("\n=== the sample to buy, if T2 says it is owed ===")
    sel = np.where(ok & (T > 0))[0]
    if len(sel):
        order = sel[np.argsort(P[sel])]
        pick = order[np.linspace(0, len(order) - 1, min(12, len(order))).astype(int)]
        out["retrain_sample"] = [
            {
                "cell": rows[i]["cell"],
                "model_id": rows[i]["model_id"],
                "params": rows[i]["params"],
                "val_r": rows[i]["val_r"],
                "D": rows[i]["D"],
                "ep": rows[i]["ep"],
                "req": rows[i]["req"],
            }
            for i in pick
        ]
        for i in pick:
            r = rows[i]
            print(
                f"  {r['cell']:>34} {r['model_id']:>14} {r['params']:>10,}p  D={r['D']:>7,}  "
                f"{r['ep']}/{r['req']} ep  val {r['val_r']:.4f}"
            )
    Path(a.out).write_text(json.dumps(out, indent=2, default=str))
    print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
