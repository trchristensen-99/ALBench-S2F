"""Do the two human validation row-sets share their TEST rows (arm hb215, companion check)?

WHY this is a separate, load-bearing check. `hb215` refuses to stack across the two validation
row-sets at D=300k, which leaves 80 models (the `sz_*` / `cp_chrtrain_*` cells) out of every
recommendation. The obvious question -- "are those 80 any good?" -- can only be answered if the
two groups are scored against the SAME test rows. If they are, a test-r comparison across the
groups is legitimate even though a validation-fitted stack across them is not, and the exclusion
costs exactly what the test numbers say it costs. If they are not, the two numbers may not be put
in the same sentence at all, and saying so is the finding.

The check is array identity, not a shape match and not a mean: two different 31,435-row test sets
can share a length and a mean.

Usage (one CPU job, under a minute):
    python scripts/analysis/hb215_rowset_identity_dec30.py
"""

from __future__ import annotations

import glob
import json
import os
from pathlib import Path

import numpy as np

K = os.environ.get("K", "/grid/koo/home/christen/nov25_extra")
D = 300000
EVO_ARMS = ("arm1", "arm2", "arm3", "arm4", "arm5")


def main() -> None:
    dirs = sorted(glob.glob(f"{K}/outputs/ar195/*_d{D}"))
    dirs += [f"{K}/outputs/cx181", f"{K}/outputs/c1_top8_tuned"]
    dirs += [f"{K}/outputs/evoloop_k562/{a}" for a in EVO_ARMS]

    groups: dict = {}
    for d in dirs:
        lp = f"{d}/labels.npz"
        if not os.path.isdir(d) or not os.path.exists(lp):
            continue
        L = {k: v for k, v in np.load(lp).items()}
        vl = L["val_labels"]
        vl = vl[:, 0] if vl.ndim > 1 else vl
        key = (len(vl), float(np.asarray(vl, np.float64).sum()))
        groups.setdefault(key, []).append((d, L))

    order = sorted(groups, key=lambda k: -len(groups[k]))
    print(f"[row-sets] {len(order)} distinct validation row-sets at D={D}")
    for k in order:
        print(f"   {k}: {len(groups[k])} cells -> {[Path(x[0]).name for x in groups[k]][:6]} ...")
    if len(order) < 2:
        print("[done] only one validation row-set; nothing to compare")
        return

    a_dir, A = groups[order[0]][0]
    b_dir, B = groups[order[1]][0]
    print(f"\n[A] {Path(a_dir).name}\n[B] {Path(b_dir).name}")

    out = {"A": Path(a_dir).name, "B": Path(b_dir).name, "keys": {}}
    for key in sorted(set(A) & set(B)):
        if not (key.startswith(("test_", "oracle_"))):
            continue
        x, y = np.asarray(A[key]), np.asarray(B[key])
        same_shape = x.shape == y.shape
        identical = bool(same_shape and np.array_equal(x, y))
        out["keys"][key] = dict(shape_A=list(x.shape), shape_B=list(y.shape), identical=identical)
        print(
            f"   {key:26s} A{str(x.shape):>14s} B{str(y.shape):>14s} "
            f"{'IDENTICAL' if identical else ('same shape, DIFFERENT values' if same_shape else 'DIFFERENT shape')}"
        )

    vA = np.asarray(A["val_labels"], np.float64)
    vB = np.asarray(B["val_labels"], np.float64)
    out["val_identical"] = bool(vA.shape == vB.shape and np.array_equal(vA, vB))
    print(
        f"\n   val_labels identical: {out['val_identical']} (expected False -- that is the split)"
    )

    core = [k for k in ("test_oracle", "test_true") if k in out["keys"]]
    verdict = all(out["keys"][k]["identical"] for k in core) and bool(core)
    out["test_rows_shared"] = verdict
    print(
        "\n[verdict] "
        + (
            "the two groups SHARE their test rows: a test-r comparison across them is legitimate "
            "(a validation-fitted stack across them still is not)"
            if verdict
            else "the two groups DO NOT share their test rows: their test numbers may not be "
            "compared, and the 80-model group has no comparable score at all"
        )
    )
    Path(f"{K}/outputs/hb215_rowset_identity.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
