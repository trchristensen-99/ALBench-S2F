"""Stage C: does ranking by predicted ACTIVITY alone match ranking by epistemic uncertainty?

Reads partial runs too -- the comparison that matters is one row against another, and both
accumulate seeds at the same rate, so a provisional answer is available long before the grid
finishes. The run count is printed so a thin row is never mistaken for a settled one.
"""

from __future__ import annotations

import glob
import json
import os

import numpy as np

K = "/grid/koo/home/christen/nov25_extra"
HEAD = ("test_genomic", "test_ood", "test_random_32k", "test_sub_high")


def main() -> int:
    agg: dict[tuple[str, str], list[dict]] = {}
    pools: dict[tuple[str, str], set[str]] = {}
    for d in sorted(glob.glob(f"{K}/outputs/pm126/*")):
        metas = sorted(glob.glob(f"{d}/*/r*_meta.json"))
        if not metas:
            continue
        tag = os.path.basename(d)
        mix, _, rule_rep = tag.split("_", 2)
        rule, rep = rule_rep.rsplit("_rep", 1)
        key = (mix, rule)
        agg.setdefault(key, []).extend(json.load(open(m))["report"] for m in metas)
        pools.setdefault(key, set()).add(rep)

    print(
        f"{'mixture':<9}{'rule':<22}"
        + "".join(f"{e.replace('test_', ''):>11}" for e in HEAD)
        + f"{'seeds':>7}{'pools':>7}"
    )
    for mix in sorted({m for m, _ in agg}):
        keys = [k for k in agg if k[0] == mix]
        for key in sorted(keys, key=lambda k: -float(np.mean([r["test_ood"] for r in agg[k]]))):
            reps = agg[key]
            line = f"{mix:<9}{key[1]:<22}"
            for e in HEAD:
                v = [r[e] for r in reps if e in r]
                line += f"{np.mean(v):>11.4f}" if v else f"{'-':>11}"
            print(line + f"{len(reps):>7}{len(pools[key]):>7}")
        print()

    # The one comparison the stage exists for, stated explicitly rather than left to the eye.
    for mix in sorted({m for m, _ in agg}):
        ea, ep, rn = (
            agg.get((mix, "expected_activity")),
            agg.get((mix, "epistemic")),
            agg.get((mix, "random")),
        )
        if not (ea and ep):
            continue
        d_ood = float(np.mean([r["test_ood"] for r in ea]) - np.mean([r["test_ood"] for r in ep]))
        base = f" (random {np.mean([r['test_ood'] for r in rn]):.4f})" if rn else ""
        print(
            f"{mix}: expected_activity - epistemic on OOD = {d_ood:+.4f}{base}"
            f"   [between-pool sd ~0.020, so |delta| < 0.04 is not yet a difference]"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
