"""Read the composition x size x rule grid.

The question the grid exists to answer is whether pool size does anything that composition
does not. So every table here is printed with the `random` rule beside the `epistemic` one:
random selects proportionally and is scale-free by construction, so its spread across sizes is
the noise floor that any epistemic size effect has to clear.
"""

from __future__ import annotations

import collections
import glob
import json
import os

import numpy as np

K = "/grid/koo/home/christen/nov25_extra"
SIZES = (100_000, 300_000, 1_000_000)
HEAD = ("test_genomic", "test_ood", "test_random_32k", "test_ins_low", "test_sub_high")


def load() -> list[dict]:
    rows = []
    for d in sorted(os.listdir(f"{K}/outputs/pm124")):
        p = f"{K}/outputs/pm124/{d}"
        if not os.path.isdir(p) or d.startswith("bank"):
            continue
        metas = sorted(glob.glob(f"{p}/*/r*_meta.json"))
        if not metas:
            continue
        name, sz, rule = d.rsplit("_", 2)
        reps = [json.load(open(m))["report"] for m in metas]
        keys = set(reps[0]) & set.intersection(*(set(r) for r in reps))
        row = {"name": name, "size": int(sz), "rule": rule, "n": len(reps)}
        for k in keys:
            row[k] = float(np.mean([r[k] for r in reps]))
            row["sd_" + k] = (
                float(np.std([r[k] for r in reps], ddof=1)) if len(reps) > 1 else np.nan
            )
        rows.append(row)
    return rows


def selected_mix(name: str, sz: int, rule: str) -> str:
    f = f"{K}/pools/sel_pm124_{name}_{sz}_{rule}.npz"
    if not os.path.exists(f):
        return ""
    s = np.asarray(np.load(f, allow_pickle=True)["source"], dtype=object)[30_000:]
    c = collections.Counter(s)
    return " ".join(f"{k[:9]}:{100 * v / len(s):.0f}" for k, v in sorted(c.items()))


def main() -> int:
    rows = load()
    print(f"cells {len(rows)}  seeds/cell {sorted({r['n'] for r in rows})}")
    avail = sorted(k for k in rows[0] if k.startswith("test_") and not k.startswith("sd_"))
    print(f"endpoints available: {len(avail)}")
    print()

    names = sorted({r["name"] for r in rows})
    for ep in HEAD:
        if ep not in rows[0]:
            continue
        print(
            f"=== {ep}   (rows=composition, cols=pool size; 'rand' = the random-rule control at 300k)"
        )
        print(
            f"{'composition':<20}"
            + "".join(f"{s:>12,}" for s in SIZES)
            + f"{'slope':>9}{'rand@300k':>11}"
        )
        for nm in names:
            cells = {r["size"]: r for r in rows if r["name"] == nm and r["rule"] == "epistemic"}
            line = f"{nm:<20}"
            vals = []
            for s in SIZES:
                v = cells.get(s, {}).get(ep)
                vals.append(v)
                line += f"{v:>12.4f}" if v is not None else f"{'-':>12}"
            got = [v for v in vals if v is not None]
            line += f"{(got[-1] - got[0]):>9.4f}" if len(got) > 1 else f"{'-':>9}"
            rc = [r for r in rows if r["name"] == nm and r["rule"] == "random"]
            line += f"{rc[0][ep]:>11.4f}" if rc and ep in rc[0] else f"{'-':>11}"
            print(line)
        print()

    print("=== what the rule actually selected (% of the 30,000 chosen), union6 only")
    for s in SIZES:
        print(f"  epistemic @ {s:>9,}:  {selected_mix('union6', s, 'epistemic')}")
    print(f"  random    @ {300_000:>9,}:  {selected_mix('union6', 300_000, 'random')}")
    print()

    print("=== seed-to-seed sd within a cell (the floor any effect must clear)")
    for ep in HEAD:
        sds = [r["sd_" + ep] for r in rows if "sd_" + ep in r and np.isfinite(r["sd_" + ep])]
        if sds:
            print(f"  {ep:<18} median {np.median(sds):.4f}  max {np.max(sds):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
