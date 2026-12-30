#!/usr/bin/env python3
"""Two questions, both answered from artefacts already on disk, so the V100 cap is
measured rather than assumed.

Q1 (SIZING): what is the V100:H100 time factor at YEAST D=30k? GPU_FACTORS says 5.0,
    re-measured 5.02x/4.94x -- but at D=75k/300k on HUMAN data. tb253 ran the same
    architectures, same seed, same fixed 150 epochs, on BOTH classes, so the ratio of
    train_time_sec is the factor at the size and task that actually matters, for zero GPU.

Q2 (POOLING): given equal EPOCHS, does GPU class move the answer? Same matched pairs,
    compare val_pearson. If the delta sits inside the seed floor the two classes pool.

Also tallies the 31 existing y230 cells: models per cell, GPU drawn, cap, stop_reason,
epochs. The cap only compute-matches if it actually BINDS on H100 -- if H100 cells were
converging before 20 min, a 100-min V100 cell would train strictly longer, not equally.
"""

from __future__ import annotations

import json
import os
import re
from collections import defaultdict
from glob import glob

TB = "/grid/koo/home/christen/nov25_extra/outputs/tb253"
Y230 = "/grid/koo/home/christen/nov25_extra/outputs/y230"


def load(p):
    try:
        with open(p) as fh:
            return json.load(fh)
    except Exception as e:
        return {"__err__": str(e)}


def cls_of(gpu: str) -> str:
    g = (gpu or "").lower()
    if "h100" in g:
        return "h100"
    if "v100" in g:
        return "v100"
    return "other:" + (gpu or "none")


print("=" * 78)
print("Q1/Q2  tb253: matched arch x seed x epochs on BOTH GPU classes")
print("=" * 78)

rows = defaultdict(dict)  # (arm_dir, model_id) -> cls -> meta
for cls in ("v100", "h100"):
    for f in glob(f"{TB}/{cls}/*/*_meta.json"):
        m = load(f)
        if "__err__" in m:
            print(f"  ERR {f}: {m['__err__']}")
            continue
        key = (os.path.basename(os.path.dirname(f)), m.get("model_id"))
        rows[key][cls] = m

paired = {k: v for k, v in rows.items() if "v100" in v and "h100" in v}
print(f"metas found: {sum(len(v) for v in rows.values())}   PAIRED (both classes): {len(paired)}")
if not paired:
    print("  !! no matched pairs -- cannot answer either question from tb253")

print()
hdr = f"{'cell':<42} {'D':>6} {'seed':>8} {'ep':>7} {'t_v100':>9} {'t_h100':>9} {'ratio':>7} {'r_v100':>8} {'r_h100':>8} {'dr':>8}"
print(hdr)
print("-" * len(hdr))

ratios_by_D = defaultdict(list)
deltas_by_D = defaultdict(list)
for key in sorted(paired):
    v, h = paired[key]["v100"], paired[key]["h100"]
    ev, eh = v.get("epochs_run"), h.get("epochs_run")
    tv, th = v.get("train_time_sec"), h.get("train_time_sec")
    rv, rh = v.get("val_pearson"), h.get("val_pearson")
    D = v.get("D")
    same_ep = ev == eh
    ratio = (tv / th) if (tv and th) else float("nan")
    # per-epoch ratio, in case epoch counts ever differ
    if ev and eh and tv and th:
        ratio = (tv / ev) / (th / eh)
    dr = (rv - rh) if (rv is not None and rh is not None) else float("nan")
    flag = "" if same_ep else "  <-- EPOCHS DIFFER"
    print(
        f"{key[0][:42]:<42} {D!s:>6} {v.get('seed')!s:>8} "
        f"{(str(ev) + '/' + str(eh)):>7} {tv:>9.1f} {th:>9.1f} {ratio:>7.2f} "
        f"{rv:>8.4f} {rh:>8.4f} {dr:>+8.4f}{flag}"
    )
    ratios_by_D[D].append(ratio)
    deltas_by_D[D].append(dr)

print()
print("PER-EPOCH TIME RATIO  v100/h100   (GPU_FACTORS assumes 5.0)")
for D in sorted(ratios_by_D, key=lambda x: (x is None, x)):
    rs = ratios_by_D[D]
    rs_s = sorted(rs)
    print(
        f"  D={D!s:<8} n={len(rs):<3} mean={sum(rs) / len(rs):.3f}  "
        f"min={rs_s[0]:.3f}  max={rs_s[-1]:.3f}"
    )
allr = [r for rs in ratios_by_D.values() for r in rs]
if allr:
    print(f"  ALL      n={len(allr):<3} mean={sum(allr) / len(allr):.3f}")

print()
print("VAL PEARSON DELTA  v100 - h100  (same seed, same epochs -> pooling evidence)")
for D in sorted(deltas_by_D, key=lambda x: (x is None, x)):
    ds = deltas_by_D[D]
    ads = [abs(d) for d in ds]
    print(f"  D={D!s:<8} n={len(ds):<3} mean={sum(ds) / len(ds):+.5f}  max|d|={max(ads):.5f}")
alld = [d for ds in deltas_by_D.values() for d in ds]
if alld:
    print(
        f"  ALL      n={len(alld):<3} mean={sum(alld) / len(alld):+.5f}  "
        f"max|d|={max(abs(d) for d in alld):.5f}"
    )

print()
print("=" * 78)
print("y230: the 31 cells on disk -- models, GPU class, cap, and whether the cap BINDS")
print("=" * 78)
hdr2 = (
    f"{'cell':<26} {'n':>3} {'gpu':>6} {'cap_s':>7} {'best_val':>9} "
    f"{'ep_med':>7} {'time_cap':>8} {'early':>6} {'compl':>6} {'other':>6}"
)
print(hdr2)
print("-" * len(hdr2))


def arm_of(c):
    return re.sub(r"^y230_", "", re.sub(r"_r\d+$", "", c))


tot_models = 0
per_arm = defaultdict(list)
classes_seen = defaultdict(int)
caps_seen = defaultdict(int)
for d in sorted(glob(f"{Y230}/y230_*")):
    if not os.path.isdir(d):
        continue
    cell = os.path.basename(d)
    metas = [load(f) for f in sorted(glob(f"{d}/*_meta.json"))]
    metas = [m for m in metas if "__err__" not in m]
    n = len(metas)
    tot_models += n
    if n == 0:
        print(f"{cell:<26} {0:>3}   (no models)")
        per_arm[arm_of(cell)].append((cell, 0, None))
        continue
    reasons = defaultdict(int)
    eps, vals = [], []
    for m in metas:
        reasons[m.get("stop_reason", "MISSING")] += 1
        if m.get("epochs_trained") is not None:
            eps.append(m["epochs_trained"])
        v = m.get("best_val_pearson", m.get("val_pearson"))
        if v is not None:
            vals.append(v)
        classes_seen[cls_of(m.get("gpu"))] += 1
        caps_seen[m.get("time_cap_s")] += 1
    gset = {cls_of(m.get("gpu")) for m in metas}
    cset = {m.get("time_cap_s") for m in metas}
    ep_med = sorted(eps)[len(eps) // 2] if eps else None
    best = max(vals) if vals else None
    print(
        f"{cell:<26} {n:>3} {('/'.join(sorted(gset)))[:6]:>6} "
        f"{('/'.join(str(c) for c in sorted(cset, key=str)))[:7]:>7} "
        f"{(f'{best:.4f}' if best is not None else '-'):>9} {ep_med!s:>7} "
        f"{reasons.get('time_cap', 0):>8} {reasons.get('early_stop', 0):>6} "
        f"{reasons.get('completed', 0):>6} "
        f"{sum(v for k, v in reasons.items() if k not in ('time_cap', 'early_stop', 'completed')):>6}"
    )
    per_arm[arm_of(cell)].append((cell, n, best))

print()
print(f"TOTAL cells={sum(len(v) for v in per_arm.values())}  models={tot_models}")
print(f"GPU classes across all models: {dict(classes_seen)}")
print(f"time_cap_s values across all models: {dict(caps_seen)}")
print()
print("PER ARM (this is the base-underweighting the new cells must not make worse)")
print(f"{'arm':<12} {'cells':>5} {'models':>7} {'mean n/cell':>12} {'cell-best mean':>15}")
for arm in sorted(per_arm):
    cs = per_arm[arm]
    ns = [n for _, n, _ in cs]
    bs = [b for _, _, b in cs if b is not None]
    print(
        f"{arm:<12} {len(cs):>5} {sum(ns):>7} {sum(ns) / len(ns):>12.1f} "
        f"{(sum(bs) / len(bs) if bs else float('nan')):>15.4f}"
    )
