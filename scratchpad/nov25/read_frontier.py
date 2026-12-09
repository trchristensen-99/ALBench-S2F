"""The allocation frontier: what each rung costs the objective it is not optimised for.

Scores every rung under the two objectives that were found to conflict, using the same
endpoint definitions and the same effect-endpoint scorer as the profile analysis, so the
numbers here and there are comparable. Raw r is reported alongside the z-score, because a
z-score hides whether a gap is large in the units anyone cares about.
"""

from __future__ import annotations

import glob
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_panel_selection import arm_members  # noqa: E402

K = "/grid/koo/home/christen/nov25_extra"
P1 = [
    "D:snv",
    "D:sub_low",
    "D:sub_med",
    "D:sub_high",
    "D:ins_low",
    "D:ins_med",
    "D:ins_high",
    "D:del_low",
    "D:del_med",
    "D:del_high",
    "D:inversion",
    "D:translocation",
    "genomic",
]
P2 = ["ood"]


def main() -> int:
    rungs: dict[int, list[dict[str, float]]] = {}
    for d in sorted(glob.glob(f"{K}/outputs/pm127/frontier-d*")):
        share = int(os.path.basename(d).split("_")[0].replace("frontier-d", ""))
        for sub in sorted(glob.glob(f"{d}/*")):
            mem = arm_members(Path(sub)) if os.path.isdir(sub) else None
            if mem:
                rungs.setdefault(share, []).extend(mem)
    if not rungs:
        print("no frontier cells found")
        return 1

    have = set.intersection(*(set(m) for v in rungs.values() for m in v))
    p1 = [e for e in P1 if e in have]
    p2 = [e for e in P2 if e in have]
    print(f"rungs {sorted(rungs)}   P1 endpoints {len(p1)}   P2 endpoints {len(p2)}")
    print(
        f"{'design share':>13}{'P1 mean r':>12}{'P1 sd':>8}{'P2 (ood)':>11}{'P2 sd':>8}{'runs':>6}"
    )
    tab = {}
    for s in sorted(rungs):
        mem = rungs[s]
        a = np.array([[m[e] for e in p1] for m in mem if all(e in m for e in p1)])
        b = np.array([m[p2[0]] for m in mem if p2[0] in m])
        tab[s] = (a.mean(), b.mean())
        print(
            f"{s:>12}%{a.mean():>12.4f}{a.mean(1).std(ddof=1):>8.4f}"
            f"{b.mean():>11.4f}{b.std(ddof=1):>8.4f}{len(mem):>6}"
        )

    print()
    best1 = max(tab, key=lambda s: tab[s][0])
    best2 = max(tab, key=lambda s: tab[s][1])
    print(f"P1 (variant-effect + genomic) peaks at design share {best1}%")
    print(f"P2 (design / high-activity)   peaks at design share {best2}%")
    print()
    print("cost of each rung relative to the rung that objective would pick alone:")
    print(f"{'design share':>13}{'P1 loss':>10}{'P2 loss':>10}{'worst-case loss':>18}")
    for s in sorted(tab):
        l1, l2 = tab[best1][0] - tab[s][0], tab[best2][1] - tab[s][1]
        print(f"{s:>12}%{l1:>10.4f}{l2:>10.4f}{max(l1, l2):>18.4f}")
    mini = min(tab, key=lambda s: max(tab[best1][0] - tab[s][0], tab[best2][1] - tab[s][1]))
    print(f"\nminimax rung (smallest worst-case loss across the two objectives): {mini}% design")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
