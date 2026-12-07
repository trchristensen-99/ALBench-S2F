"""Does pool size buy anything once composition is held fixed?

pc123 offers 600,000 candidates -- the smallest ps119 rung -- stocked to the mixture the
10,000,000 rung actually selected. If it matches the 10M result, size was only ever acting as
a mixture dial and should be set directly. If 10M still wins, depth inside a reservoir is
worth something on its own.
"""

from __future__ import annotations

import glob
import json
import os

import numpy as np

K = "/grid/koo/home/christen/nov25_extra"
HEAD = ("test_genomic", "test_ood", "test_random_32k", "test_ins_low", "test_sub_high")


def cells(root: str, pat: str) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for d in sorted(glob.glob(f"{K}/outputs/{root}/{pat}")):
        metas = sorted(glob.glob(f"{d}/*/r*_meta.json"))
        if metas:
            out[os.path.basename(d)] = [json.load(open(m))["report"] for m in metas]
    return out


def agg(reps: list[dict], ep: str) -> tuple[float, float, int]:
    v = [r[ep] for r in reps if ep in r]
    return (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else np.nan, len(v))


def main() -> int:
    ps = cells("ps119", "rep*_epistemic")
    pc = cells("pc123", "rep*_match10m")

    def pool(d: dict, key) -> list[dict]:
        return [r for k, v in d.items() if key(k) for r in v]

    arms = {
        "ps119  600k, equal 1/6 mixture": pool(ps, lambda k: "_600000_" in k),
        "ps119   10M, equal 1/6 mixture": pool(ps, lambda k: "_10000000_" in k),
        "pc123  600k, 10M's own mixture": pool(pc, lambda k: True),
    }
    print("rows are independent replicates pooled; n = seeds x reps")
    print(f"{'arm':<34}" + "".join(f"{e.replace('test_', ''):>14}" for e in HEAD) + f"{'n':>5}")
    for name, reps in arms.items():
        if not reps:
            print(f"{name:<34}  (no cells found)")
            continue
        line = f"{name:<34}"
        for ep in HEAD:
            m, s, n = agg(reps, ep)
            line += f"{m:>9.4f}+-{s:<3.3f}" if np.isfinite(s) else f"{m:>14.4f}"
        print(line + f"{len(reps):>5}")

    print()
    print("the two differences that matter")
    a, b, c = (
        arms["ps119  600k, equal 1/6 mixture"],
        arms["ps119   10M, equal 1/6 mixture"],
        arms["pc123  600k, 10M's own mixture"],
    )
    if a and b and c:
        for ep in HEAD:
            ma, mb, mc = agg(a, ep)[0], agg(b, ep)[0], agg(c, ep)[0]
            size_effect = mb - ma
            comp_only = mc - ma
            share = f"{100 * comp_only / size_effect:.0f}%" if abs(size_effect) > 1e-6 else "n/a"
            print(
                f"  {ep:<18} 600k->10M {size_effect:+.4f} | composition alone {comp_only:+.4f} "
                f"| composition explains {share} of it"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
