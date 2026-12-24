"""Is the time cap biasing the architecture ranking, or only its wall clock?

The cap is doing what it was set to; the question is whether the search is learning
"large models score poorly" when the truth is "large models did not finish". That is
decidable from the metas, and the answer decides whether to raise it:

  * If truncated models score the SAME as completed ones, the cap costs wall clock and
    nothing else, and raising it buys nothing.
  * If truncated models score WORSE, every architecture that needs time is being ranked
    below one that does not, and the leaderboard the proposer reads -- and refines from
    via --elites -- is built on that. The bias then compounds round over round.

The confound to keep in view: truncation is not assigned at random. A model is truncated
BECAUSE it is big or slow, and big/slow models might genuinely be worse here. So the
score gap alone cannot separate "unfinished" from "bad". What can is progress at the
point of truncation: a truncated model that reached 95 of 120 epochs is nearly done and
should score near a completed one, while one stopped at 10 of 120 is being reported at a
learning rate it was never meant to be evaluated at. Scoring by COMPLETION FRACTION is
the test, and it is reported below.

Usage: ar195_truncation.py <dir-or-glob> [more ...]
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np

dirs: list[Path] = []
for pat in sys.argv[1:]:
    dirs += [Path(p) for p in sorted(glob.glob(pat)) if Path(p).is_dir()]
if not dirs:
    sys.exit("no cell directories matched")

rows = []
for d in dirs:
    for mp in sorted(d.glob("r*_arch_*_meta.json")):
        try:
            m = json.load(open(mp))
        except Exception:
            continue
        if m.get("val_pearson") is None:
            continue
        tc = m.get("train_config") or {}
        rows.append(
            {
                "cell": d.name,
                "r": float(m["val_pearson"]),
                "rdiff": m.get("val_pearson_diff"),
                "params": m.get("n_params") or 0,
                "batch": tc.get("batch_size") or 0,
                "ep": m.get("epochs_trained") or 0,
                "req": m.get("epochs_requested") or tc.get("epochs") or 0,
                "cap_s": m.get("time_cap_s") or 0,
                "secs": m.get("train_time_sec") or 0,
                "trunc": bool(m.get("truncated_by_time")),
                "stop": m.get("stop_reason"),
                "gpu": "H100" if "H100" in str(m.get("gpu", "")) else "V100",
            }
        )

if not rows:
    sys.exit("no scored models")
n = len(rows)
tr = [x for x in rows if x["trunc"]]
co = [x for x in rows if not x["trunc"]]
print(
    f"{n} scored models: {len(tr)} truncated by the cap ({100 * len(tr) / n:.0f}%), {len(co)} not"
)
print(
    f"stop_reason: { {s: sum(1 for x in rows if x['stop'] == s) for s in {y['stop'] for y in rows}} }"
)


def seg(label, xs):
    if not xs:
        return f"  {label:28s} n=0"
    r = np.array([x["r"] for x in xs])
    p = np.array([x["params"] for x in xs], float)
    b = np.array([x["batch"] for x in xs], float)
    f = np.array([x["ep"] / x["req"] if x["req"] else np.nan for x in xs])
    return (
        f"  {label:28s} n={len(xs):3d}  val_r med {np.median(r):.4f} max {r.max():.4f}  "
        f"params med {np.median(p) / 1e6:5.2f}M  batch med {np.median(b):6.0f}  "
        f"epochs done med {np.nanmedian(f) * 100:3.0f}%"
    )


print("\n--- the headline comparison ---")
print(seg("completed", co))
print(seg("truncated", tr))
if tr and co:
    d = np.median([x["r"] for x in co]) - np.median([x["r"] for x in tr])
    print(f"  >> median val_r penalty for being truncated: {d:+.4f}")

print("\n--- truncated models split by HOW FAR they got (the confound test) ---")
# If the penalty is caused by not finishing, it shrinks as completion rises. If instead it
# is flat across completion, the truncated models were simply worse architectures and the
# cap is not what is ranking them.
bands = [(0.0, 0.5), (0.5, 0.8), (0.8, 0.95), (0.95, 1.01)]
for lo, hi in bands:
    sel = [x for x in tr if x["req"] and lo <= x["ep"] / x["req"] < hi]
    print(seg(f"truncated {lo:.0%}-{hi:.0%} done", sel))

print("\n--- what gets truncated ---")
for key, lab in (("params", "parameters"), ("batch", "batch size")):
    v = np.array([x[key] for x in rows], float)
    t = np.array([x["trunc"] for x in rows], float)
    ok = np.isfinite(v) & (v > 0)
    if ok.sum() > 3 and v[ok].std() > 0:
        print(f"  corr(truncated, {lab:11s}) = {np.corrcoef(v[ok], t[ok])[0, 1]:+.3f}")
v = np.array([x["params"] for x in rows], float)
r = np.array([x["r"] for x in rows])
ok = v > 0
if ok.sum() > 3:
    print(f"  corr(val_r,     parameters) = {np.corrcoef(v[ok], r[ok])[0, 1]:+.3f}")

print("\n--- how much cap would have been enough ---")
# train_time_sec is what the model actually used; for a truncated model that is the cap.
# Scaling it by the fraction of the schedule left gives the cap that would have finished it.
need = [x["secs"] / (x["ep"] / x["req"]) / 60 for x in tr if x["req"] and x["ep"] and x["secs"]]
caps = sorted({x["cap_s"] / 60 for x in rows if x["cap_s"]})
print(f"  caps in force: {', '.join(f'{c:.0f}min' for c in caps)}")
if need:
    need = np.array(need)
    for q in (50, 75, 90):
        print(
            f"  cap needed to finish p{q} of the truncated models: {np.percentile(need, q):6.0f} min"
        )
    print(f"  worst: {need.max():.0f} min")

print("\n--- per cell ---")
cells: dict[str, list] = {}
for x in rows:
    cells.setdefault(x["cell"], []).append(x)
for c, xs in sorted(cells.items(), key=lambda kv: -sum(y["trunc"] for y in kv[1]) / len(kv[1])):
    t = sum(x["trunc"] for x in xs)
    rr = [x["r"] for x in xs]
    print(
        f"  {c:38s} n={len(xs):2d} truncated {t:2d} ({100 * t / len(xs):3.0f}%)  "
        f"val_r med {np.median(rr):.4f} max {max(rr):.4f}  {xs[0]['gpu']}"
    )
