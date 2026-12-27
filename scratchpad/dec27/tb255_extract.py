"""Write y230's own model sources to files the floor wave can train, spanning parameter count.

The networks come from each meta's `source` field, so the wave trains exactly what y230
produced. They are chosen to SPAN the parameter range rather than to top the leaderboard: the
question next door is whether capacity buys anything (it does not -- corr(params, val_r) is
-0.11 over all ar195 runs and -0.34 over the uncensored ones), so a floor measured only on
models of one size could not be applied to a comparison that varies size.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--yeast", required=True)
    ap.add_argument("--archdir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=10)
    a = ap.parse_args()

    rows = []
    for p in Path(a.yeast).rglob("*_meta.json"):
        try:
            m = json.load(open(p))
        except Exception:
            continue
        if not isinstance(m, dict) or not m.get("source") or m.get("val_pearson") is None:
            continue
        if m.get("truncated_by_time"):
            continue
        m["_cell"] = p.parent.name
        rows.append(m)
    rows.sort(key=lambda m: -float(m["val_pearson"]))
    seen, keep = set(), []
    for m in rows:
        k = (m.get("idea") or "")[:60]
        if k in seen:
            continue
        seen.add(k)
        keep.append(m)
        if len(keep) >= 30:
            break
    # span the parameter range: sort by size and take evenly spaced picks
    keep.sort(key=lambda m: int(m["n_params"]))
    if len(keep) > a.n:
        step = (len(keep) - 1) / (a.n - 1)
        keep = [keep[round(i * step)] for i in range(a.n)]

    ad = Path(a.archdir)
    ad.mkdir(parents=True, exist_ok=True)
    for f in ad.glob("c*.py"):
        f.unlink()
    out = []
    for i, m in enumerate(keep, 1):
        name = f"c{i:02d}"
        (ad / f"{name}.py").write_text(m["source"])
        spe = float(m["train_time_sec"]) / max(int(m["epochs_trained"]), 1)
        out.append(
            {
                "name": name,
                "cell": m["_cell"],
                "model_id": m["model_id"],
                "n_params": int(m["n_params"]),
                "val_pearson": float(m["val_pearson"]),
                "sec_per_epoch_h100": spe,
                "idea": m.get("idea"),
            }
        )
        print(
            f"  {name}  {int(m['n_params']):>10,}p  val {float(m['val_pearson']):.4f}  "
            f"{spe:>5.1f} s/ep  {m['_cell']}/{m['model_id']}  {(m.get('idea') or '')[:40]}"
        )
    Path(a.out).write_text(json.dumps(out, indent=2))
    print(f"\nwrote {len(out)} candidates to {a.archdir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
