"""Collect the yp165 arm JSONs into the table the pair decision is read off.

Seeds are averaged and their spread reported, because a single run of this family has sd
~0.008 on r and several of the gaps here are that size. The deciding column is
r_diff^2 * var(diff): absolute contrast variance recovered, not a normalised score.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

# One evaluation set per pair carries the decision; the others are reported but do not vote.
#
# For `vaishnav` -- the disjoint reading of the Vaishnav pair -- random_shared is the only set
# that has a contrast at all, and it is a bad one: the complex and defined random test files
# are normalised differently (sd ratio 0.66), so 80% of the variance of their difference is a
# linear function of the LEVEL and is recovered by any model that predicts the level. A
# two-epoch toy already scored r_diff 0.45 there, and one run scored -0.49. Read it with that
# in mind; the honest contrast for this pair is the `vpair` test set, which is the exact join
# of the two training files and carries 0.4% level leakage.
PRIMARY = {"deboer": "test", "vpair": "test", "vaishnav": "random_shared"}
COLS = [
    ("r_a", "r_A"),
    ("r_b", "r_B"),
    ("r_diff", "r_diff"),
    ("r2var_diff", "r2*var"),
    ("varexp_diff", "vexp_d"),
    ("r2_bound_diff", "r2bound"),
    ("mse_diff", "mse_d"),
    ("var_diff", "var_d"),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--glob", default="*.json")
    ap.add_argument("--out")
    a = ap.parse_args()

    runs = defaultdict(list)
    for p in sorted(Path(a.dir).glob(a.glob)):
        if p.name.startswith("smoke_"):
            continue
        try:
            j = json.loads(p.read_text())
        except json.JSONDecodeError:
            print(f"  (skipping unreadable {p.name})")
            continue
        c = j.get("config", {})
        if "pair" not in c or "arm" not in c:
            continue
        runs[(c["pair"], c["arm"])].append(j)

    table = {}
    for (pair, arm), js in sorted(runs.items()):
        sets = sorted({s for j in js for s in j["sets"]})
        for sname in sets:
            vals = defaultdict(list)
            for j in js:
                m = j["sets"].get(sname, {})
                for k, v in m.items():
                    if isinstance(v, (int, float)) and np.isfinite(v):
                        vals[k].append(float(v))
            row = {"n_seeds": len(js), "n": int(np.mean(vals["n"])) if vals.get("n") else None}
            for k, vs in vals.items():
                if k == "n":
                    continue
                row[k] = float(np.mean(vs))
                row[k + "_sd"] = float(np.std(vs, ddof=1)) if len(vs) > 1 else float("nan")
            table[f"{pair}|{arm}|{sname}"] = row

    hdr = f"{'pair':9} {'arm':4} {'evalset':15} {'k':>2} {'n':>6} " + " ".join(
        f"{lab:>8}" for _, lab in COLS
    )
    print(hdr)
    print("-" * len(hdr))
    for key, row in table.items():
        pair, arm, sname = key.split("|")
        cells = []
        for k, _ in COLS:
            v = row.get(k)
            cells.append(f"{v:8.4f}" if isinstance(v, float) and np.isfinite(v) else f"{'-':>8}")
        star = "*" if PRIMARY.get(pair) == sname else " "
        print(
            f"{pair:9} {arm:4} {sname:15}{star}{row['n_seeds']:>2} {str(row['n']):>6} "
            + " ".join(cells)
        )
    print("\n* = the evaluation set this pair's decision is read from")
    print(
        "r2bound is r_diff^2, the ceiling a pure rescaling could reach; vexp_d above it is "
        "evidence the loss changed what was learned, not just its scale."
    )

    if a.out:
        Path(a.out).write_text(json.dumps(table, indent=1))
        print(f"-> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
