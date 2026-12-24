"""Which axis actually decorrelates residuals: corpus SIZE, or LOOP SHAPE?

The wave was redirected on an observation that could not support it. The 600k anchors
supplied six of the ten most complementary pairs among competent models, but they were the
only cells at 600k AND the only cells reading the chr-train ref+alt corpus, so "size
decorrelates" and "a different corpus decorrelates" were the same sentence. The size ladder
was built to separate them: every rung reads the one nested 639,279-row chr-train corpus and
only D moves.

This classifies every PAIR of models by what differs between them and reports residual
correlation per class. Lower = more complementary = more worth ensembling.

  within            same cell entirely -- the re-run floor every other number is read against
  shape             same D, same corpus, different loop shape
  size              same corpus, same shape, different D          <- the ladder's question
  size+shape        same corpus, both differ
  corpus            same D, different corpus                      <- the clean control:
                    chr-train 300k against reservoir-pool 300k, size held exactly equal

A quality floor is mandatory here, not optional. A third of the apparent loop effect was
models decorrelated by being unconverged, and the size axis is more exposed to that than the
loop axis, because the cap scales with D but so does per-epoch cost.

Usage: ar195_axes.py <dir-or-glob> [--min_r 0.95]
"""

from __future__ import annotations

import glob
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

argv = list(sys.argv[1:])
MIN_R = 0.95
if "--min_r" in argv:
    k = argv.index("--min_r")
    MIN_R = float(argv[k + 1])
    del argv[k : k + 2]

dirs: list[Path] = []
for pat in argv:
    dirs += [Path(p) for p in sorted(glob.glob(pat)) if Path(p).is_dir()]
if not dirs:
    sys.exit("no cell directories matched")


def pear(a, b) -> float:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    f = np.isfinite(a) & np.isfinite(b)
    if f.sum() < 3 or a[f].std() == 0 or b[f].std() == 0:
        return float("nan")
    return float(np.corrcoef(a[f], b[f])[0, 1])


models: list[dict] = []
for d in dirs:
    cfg_p, lab_p = d / "config.json", d / "labels.npz"
    if not cfg_p.exists() or not lab_p.exists():
        continue
    g = json.load(open(cfg_p)).get("args", {})
    lab = np.asarray(np.load(lab_p, allow_pickle=True)["val_labels"], np.float64)
    if lab.ndim == 1:
        lab = lab[:, None]
    # The corpus a cell read is part of its identity: the reservoir pool and the chr-train
    # ref+alt cache are different sequence sets, not two sizes of one.
    pool = Path(str(g.get("reservoir_cache", ""))).name
    corpus = "chrtrain" if "chr_train" in pool else ("reservoir" if pool else "?")
    for mp in sorted(d.glob("r*_arch_*_meta.json")):
        try:
            m = json.load(open(mp))
            vp = np.asarray(
                np.load(mp.with_name(mp.name.replace("_meta.json", ".npz")), allow_pickle=True)[
                    "val_pred"
                ],
                np.float64,
            )
        except Exception:
            continue
        if m.get("val_pearson") is None or float(m["val_pearson"]) < MIN_R:
            continue
        if vp.ndim == 1:
            vp = vp[:, None]
        models.append(
            {
                "cell": d.name,
                "id": m.get("model_id", mp.stem),
                "D": int(g.get("D", 0)),
                "shape": f"{g.get('rounds')}x{g.get('per_round')}",
                "corpus": corpus,
                "pred": vp,
                "lab": lab,
                "r": float(m["val_pearson"]),
                "params": m.get("n_params") or 0,
                "trunc": bool(m.get("truncated_by_time")),
            }
        )

print(f"{len(models)} models at val_r floor {MIN_R} across {len(dirs)} cells")
if len(models) < 3:
    sys.exit("not enough models above the floor")

rows = []
for a, b in combinations(range(len(models)), 2):
    A, B = models[a], models[b]
    if A["pred"].shape[0] != B["pred"].shape[0]:
        continue
    pa, pb = A["pred"][:, 0], B["pred"][:, 0]
    la, lb = A["lab"][:, 0], B["lab"][:, 0]
    if A["cell"] == B["cell"]:
        cls = "within"
    elif A["corpus"] != B["corpus"]:
        cls = "corpus" if A["D"] == B["D"] else "corpus+size"
    elif A["D"] == B["D"]:
        cls = "within" if A["shape"] == B["shape"] else "shape"
        if A["shape"] == B["shape"]:
            cls = "replicate"  # different cell, identical configuration
    elif A["shape"] == B["shape"]:
        cls = "size"
    else:
        cls = "size+shape"
    rows.append((cls, pear(pa - la, pb - lb), pear(pa, pb), A, B))

print("\nRESIDUAL CORRELATION BY WHAT DIFFERS (lower = more complementary)")
print(f"  {'class':14s} {'n':>6s}  {'mean':>7s} {'median':>7s} {'p10':>7s}  vs replicate")
base = [r[1] for r in rows if r[0] == "replicate" and np.isfinite(r[1])]
base_m = np.mean(base) if base else np.nan
order = ["within", "replicate", "shape", "size", "size+shape", "corpus", "corpus+size"]
for cls in order:
    v = np.array([r[1] for r in rows if r[0] == cls and np.isfinite(r[1])])
    if not len(v):
        continue
    delta = f"{v.mean() - base_m:+.4f}" if np.isfinite(base_m) else "   n/a"
    print(
        f"  {cls:14s} {len(v):6d}  {v.mean():7.4f} {np.median(v):7.4f} "
        f"{np.percentile(v, 10):7.4f}  {delta}"
    )
print(
    "\n  `replicate` is the honest baseline: two different cells with the SAME configuration.\n"
    "  An axis only earns its place if it sits BELOW that, not below `within`."
)

print("\nSIZE AXIS IN DETAIL -- residual r between rungs (chr-train corpus only)")
Ds = sorted({m["D"] for m in models if m["corpus"] == "chrtrain"})
if len(Ds) > 1:
    print("          " + "".join(f"{d // 1000:>9d}k" for d in Ds))
    for d1 in Ds:
        line = f"  {d1 // 1000:5d}k   "
        for d2 in Ds:
            v = [
                r[1]
                for r in rows
                if np.isfinite(r[1])
                and r[3]["corpus"] == r[4]["corpus"] == "chrtrain"
                and {r[3]["D"], r[4]["D"]} == {d1, d2}
                and (d1 != d2 or r[3]["cell"] != r[4]["cell"])
            ]
            line += f"{np.mean(v):10.3f}" if v else "       n/a"
        print(line)

print("\nTRUNCATION AND QUALITY BY RUNG (chr-train corpus; floor not applied here)")
allm: dict[tuple, list] = {}
for d in dirs:
    cfg_p = d / "config.json"
    if not cfg_p.exists():
        continue
    g = json.load(open(cfg_p)).get("args", {})
    pool = Path(str(g.get("reservoir_cache", ""))).name
    if "chr_train" not in pool:
        continue
    for mp in sorted(d.glob("r*_arch_*_meta.json")):
        try:
            m = json.load(open(mp))
        except Exception:
            continue
        if m.get("val_pearson") is None:
            continue
        allm.setdefault((int(g.get("D", 0)),), []).append(m)
REF = 0.9622  # the tuned-LegNet reference every student is compared against
for (d,), ms in sorted(allm.items()):
    t = sum(1 for m in ms if m.get("truncated_by_time"))
    rs = [float(m["val_pearson"]) for m in ms]
    beat = [m for m in ms if float(m["val_pearson"]) > REF]
    bp = min((m.get("n_params") or 0) for m in beat) / 1e6 if beat else float("nan")
    print(
        f"  D={d:7,}  n={len(ms):3d}  truncated {t:3d} ({100 * t / len(ms):3.0f}%)  "
        f"val_r med {np.median(rs):.4f} max {max(rs):.4f}  "
        f"beat {REF}: {len(beat):2d}" + (f", smallest at {bp:.2f}M params" if beat else "")
    )

print(f"\nMODELS BEATING THE TUNED-LEGNET REFERENCE {REF}, by cost (accuracy per parameter)")
win = sorted([m for m in models if m["r"] > REF], key=lambda m: m["params"])
for m in win[:12]:
    print(
        f"  {m['r']:.4f}  {m['params'] / 1e6:6.2f}M  D={m['D']:,}  {m['shape']:>5s}  "
        f"{'TRUNC' if m['trunc'] else '     '}  {m['cell']}/{m['id']}"
    )
if not win:
    print("  none above the floor")
