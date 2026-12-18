"""Seed spread for the yp165 contrast columns, and the trained difference head against
subtracting the two level heads of the same model.

The arm gaps here are 0.3-0.4 in r^2*var against a seed sd of ~0.05, so the sd belongs beside
every number that is used to choose. The subtracted column answers a separate question: a
third head trained on the difference and a subtraction of the two level heads are different
estimators, and if they agree then the multi-task arm's advantage comes from sharing a trunk
rather than from supervising the contrast.
"""

from __future__ import annotations

import json
import sys

COLS = [
    "r_diff",
    "r_diff_sd",
    "r2var_diff",
    "r2var_diff_sd",
    "varexp_diff",
    "r_diff_subtracted",
    "r2var_diff_subtracted",
]


def main() -> int:
    table = json.load(open(sys.argv[1]))
    print(f"{'key':30}" + "".join(f"{c:>12}" for c in COLS))
    for key, row in table.items():
        if not (key.endswith("|test") or "random_shared" in key):
            continue
        cells = ""
        for c in COLS:
            v = row.get(c)
            cells += f"{v:12.4f}" if isinstance(v, float) and v == v else f"{'-':>12}"
        print(f"{key:30}{cells}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
