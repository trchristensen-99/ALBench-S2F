"""Is the per-model wall-clock cap sufficient? Measure it from the runs we already have.

    python scripts/analysis/cap_audit.py <outputs-dir> [<outputs-dir> ...]

The constants in ``albench/core/time_budget.py`` come from this table and nowhere else;
re-run it and edit ``MINUTES_AT_REFERENCE_D`` there when the hardware or the harness
moves. Run it under sbatch -- never on a login node.

Reads every model meta on disk and reports, per (GPU class, D):
  sec/epoch, epochs actually trained, epochs requested, and -- for runs that stopped by
  patience rather than by the clock -- the epoch at which the best val was reached.
A cap is sufficient iff cap_min*60 >= sec_per_epoch * (epoch_of_best + patience).
"""

from __future__ import annotations

import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

ROOTS = [r for r in (sys.argv[1:] or [os.environ.get("ALBENCH_OUTPUTS", "outputs")]) if r]
rows = []
for root in ROOTS:
    for p in glob.glob(os.path.join(root, "*", "*_meta.json")) + glob.glob(
        os.path.join(root, "*", "*", "*_meta.json")
    ):
        try:
            m = json.load(open(p))
        except Exception:
            continue
        if not isinstance(m, dict):
            continue
        ep = m.get("epochs_trained")
        sec = m.get("train_time_sec")
        D = m.get("D")
        tc = m.get("train_config") or {}
        if ep is None or sec is None or D is None:
            continue
        rows.append(
            {
                "D": int(D),
                "ep": int(ep),
                "sec": float(sec),
                "req": tc.get("epochs"),
                "gpu": str(m.get("gpu", "?")),
                "cap_hit": m.get("cap_hit"),
                "stop_reason": m.get("stop_reason"),
                "best_epoch": m.get("best_epoch"),
                "dir": os.path.basename(os.path.dirname(p)),
            }
        )
print(f"{len(rows):,} model metas with epochs_trained + train_time_sec")
if not rows:
    sys.exit(0)


def gclass(g):
    g = g.upper()
    if "V100" in g:
        return "V100"
    if "1G.12GB" in g or "MIG" in g:
        return "MIG"
    if "H100" in g:
        return "H100"
    return "other"


by = defaultdict(list)
for r in rows:
    by[(gclass(r["gpu"]), r["D"])].append(r)

print(
    f"\n{'gpu':6s} {'D':>8s} {'n':>6s} {'sec/ep p50':>11s} {'sec/ep p90':>11s} {'ep p50':>7s} {'ep p90':>7s} {'req p50':>8s} {'%truncated':>11s} {'%unknown':>9s}"
)
for k in sorted(by, key=lambda x: (x[0], x[1])):
    rs = by[k]
    spe = np.array([r["sec"] / max(r["ep"], 1) for r in rs])
    eps = np.array([r["ep"] for r in rs])
    req = [r["req"] for r in rs if r["req"]]
    trunc = [r for r in rs if r["cap_hit"] is True or r["stop_reason"] == "time_cap"]
    unk = [r for r in rs if r["cap_hit"] is None and r.get("stop_reason") in (None, "unknown")]
    print(
        f"{k[0]:6s} {k[1]:8,d} {len(rs):6d} {np.median(spe):11.1f} {np.percentile(spe, 90):11.1f} "
        f"{np.median(eps):7.0f} {np.percentile(eps, 90):7.0f} {np.median(req) if req else float('nan'):8.0f} "
        f"{100 * len(trunc) / len(rs):10.1f}% {100 * len(unk) / len(rs):8.1f}%"
    )

# Where does the best val actually land, among runs that clearly were NOT truncated?
print("\nEpoch of best val among runs that stopped by patience (ep < requested, not cap-hit):")
for k in sorted(by, key=lambda x: (x[0], x[1])):
    rs = [r for r in by[k] if r["req"] and r["ep"] < r["req"] and r["cap_hit"] is not True]
    if len(rs) < 5:
        continue
    eps = np.array([r["ep"] for r in rs])
    spe = np.array([r["sec"] / max(r["ep"], 1) for r in rs])
    # needed minutes to let 90% of such runs finish
    need90 = np.percentile(eps, 90) * np.percentile(spe, 90) / 60
    print(
        f"  {k[0]:6s} D={k[1]:<8,d} n={len(rs):5d}  ep p50={np.median(eps):5.0f} p90={np.percentile(eps, 90):5.0f}  "
        f"sec/ep p90={np.percentile(spe, 90):7.1f}  -> cap needed for p90: {need90:7.1f} min"
    )
