"""Which de Boer condition pair carries more recoverable contrast, at MATCHED n.

WHY THIS EXISTS. Glu/Gly caps at 1,013,124 measured sequences while Gal/Gly reaches
6,624,510. The temptation is to pick the pair with more rows. That is the wrong comparison:
if the two conditions are genuinely further apart, the smaller pair can still be the better
library target, because what the oligos buy is the DIFFERENCE and not the row count. So the
pairs have to be read at the same n, with the same parser, the same seed and the same split.

WHY THE ENDPOINT IS ABSOLUTE AND NOT A RATIO. The endpoint is ``r2_diff * var(diff)`` --
the variance of the true difference a model actually recovers, in the label's own squared
units (albench/core/contrast.py). A ratio, or ``r_diff`` alone, rewards the pair whose
differences are SMALLEST: two nearly identical conditions have a difference that is almost
all noise, and a correlation computed on what is left can be made to look respectable. That
is how a pair with a quarter of the signal wins a comparison it should lose.

WHY IT CHECKS THE SD RATIO FIRST. The complex/defined pair looked different and was not:
its two published test files were normalised differently (sd ratio 0.66), so ~80% of the
apparent difference variance was a level artefact rather than biology. A var(diff) is only
interpretable once the two columns are known to be on one scale. This script therefore
reports, before any contrast number:

  * the sd of each condition column and the sd ratio within each pair;
  * a cross-file identity check on the SHARED condition. Glycerol appears in both candidate
    pairs and glucose in two of the three files, so joining on sequence says directly
    whether the files are on one scale or two. If the shared column is not identical across
    files, no cross-pair contrast comparison means anything.

WHAT IT DOES NOT DO. It does not train anything. ``r2_diff`` is a property of a model, not
of a dataset, so the recovered figure is formed by multiplying the data's var(diff) by an
``r_diff`` measured elsewhere (yl147 / yeast_ladder, 60 epochs, same architecture, same
rung) and passed in with --r-diff. Keeping the two halves separate is deliberate: the
data half is exact and reproducible on a CPU, and the model half carries the seed noise.

Usage (one pair per task; see the companion .sbatch):

    python yc220_pair_contrast_dec30.py stats --pair-file F --label GluGly \
        --n 1013124 --out OUT.json
    python yc220_pair_contrast_dec30.py join --left pair_GluGly.tsv --left-col 2 \
        --right pair_GalGly_full.tsv --right-col 2 --out OUT.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

# The yl147/yeast_ladder split, reproduced exactly so the var(diff) reported here is the
# var(diff) of the very rows the r_diff being multiplied in was measured on.
LADDER_TEST_N = 50_000
LADDER_SEED = 0


def read_pair(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Values only. Same accept/reject rule as bin/yeast_ladder.py:load_pair, so the row
    count -- and therefore the permutation the split is drawn from -- is identical."""
    a: list[float] = []
    b: list[float] = []
    with open(path) as fh:
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) < 3:
                continue
            try:
                va, vb = float(p[1]), float(p[2])
            except ValueError:
                continue
            a.append(va)
            b.append(vb)
    return np.asarray(a, np.float64), np.asarray(b, np.float64)


def block(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """Everything that is a property of the data alone, for one set of rows."""
    d = a - b
    sa, sb = float(a.std()), float(b.std())
    r = float(np.corrcoef(a, b)[0, 1])
    return {
        "n": int(a.size),
        "mean_A": float(a.mean()),
        "mean_B": float(b.mean()),
        "sd_A": sa,
        "sd_B": sb,
        # The trap check. Far from 1.0 means the two columns are not on one scale and the
        # var(diff) below is partly a level artefact.
        "sd_ratio_A_over_B": sa / sb if sb else float("nan"),
        "r_between_conditions": r,
        "var_A": float(a.var()),
        "var_B": float(b.var()),
        "var_diff": float(d.var()),
        "mean_diff": float(d.mean()),
        # var(diff) that a pure level shift would NOT produce: under equal scales,
        # var(diff) = var_A + var_B - 2 r sd_A sd_B. Reported so the share of var(diff)
        # attributable to the sd mismatch is visible rather than inferred.
        "var_diff_if_scales_matched": float(2 * sa * sa * (1 - r)),
    }


def cmd_stats(ns: argparse.Namespace) -> int:
    t0 = time.time()
    path = Path(ns.pair_file)
    a, b = read_pair(path)
    rows = a.size
    print(f"{ns.label}: {rows:,} parsed rows from {path.name}", flush=True)

    out: dict[str, object] = {
        "label": ns.label,
        "file": str(path),
        "rows_in_file": rows,
        "ladder_seed": LADDER_SEED,
        "ladder_test_n": LADDER_TEST_N,
    }
    out["full_file"] = block(a, b)

    # Matched-n view: the same number of rows from every pair, so nothing varies but the
    # conditions. Drawn with the ladder's own rng so it is the ladder's rows.
    rng = np.random.default_rng(LADDER_SEED)
    idx = rng.permutation(rows)
    if ns.n and ns.n <= rows:
        sel = idx[: ns.n]
        out["matched_n"] = block(a[sel], b[sel])
        out["matched_n"]["requested_n"] = int(ns.n)
    else:
        out["matched_n"] = {"skipped": f"requested {ns.n} > {rows} rows"}

    # The ladder's held-out rows, which is where an r_diff measured by yl147 lives.
    te = idx[:LADDER_TEST_N]
    tr_avail = rows - LADDER_TEST_N
    out["ladder_test"] = block(a[te], b[te])
    out["ladder_train_rows_available"] = int(tr_avail)

    if ns.r_diff is not None:
        v = out["ladder_test"]["var_diff"]
        r2 = ns.r_diff**2
        out["recovered"] = {
            "r_diff_in": ns.r_diff,
            "r2_diff": r2,
            "var_diff_on_ladder_test": v,
            "contrast_signal": r2 * v,
            "source": ns.r_diff_source,
        }
    out["seconds"] = time.time() - t0
    Path(ns.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1), flush=True)
    return 0


def cmd_join(ns: argparse.Namespace) -> int:
    """Is the shared condition the SAME measurement in both files, to the last digit?

    If it is, the two pair files are on one scale and their var(diff)s are comparable. If it
    is not, every cross-pair number in this analysis is a normalisation difference wearing a
    biology costume -- which is exactly what happened to complex/defined.
    """
    t0 = time.time()
    left = {}
    with open(ns.left) as fh:
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) < 3:
                continue
            left[p[0]] = p[ns.left_col]
    print(f"left: {len(left):,} sequences", flush=True)

    shared = 0
    exact = 0
    lv: list[float] = []
    rv: list[float] = []
    with open(ns.right) as fh:
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) < 3:
                continue
            s = left.get(p[0])
            if s is None:
                continue
            shared += 1
            if s == p[ns.right_col]:
                exact += 1
            if len(lv) < ns.sample:
                try:
                    lv.append(float(s))
                    rv.append(float(p[ns.right_col]))
                except ValueError:
                    pass
    la, ra = np.asarray(lv), np.asarray(rv)
    out = {
        "left": ns.left,
        "right": ns.right,
        "left_col": ns.left_col,
        "right_col": ns.right_col,
        "n_left": len(left),
        "n_shared": shared,
        "n_exact_string_match": exact,
        "frac_exact": exact / shared if shared else float("nan"),
        "n_sampled": int(la.size),
        "r": float(np.corrcoef(la, ra)[0, 1]) if la.size > 2 else float("nan"),
        "sd_left": float(la.std()) if la.size else float("nan"),
        "sd_right": float(ra.std()) if ra.size else float("nan"),
        "max_abs_delta": float(np.abs(la - ra).max()) if la.size else float("nan"),
        "seconds": time.time() - t0,
    }
    Path(ns.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("stats")
    s.add_argument("--pair-file", required=True)
    s.add_argument("--label", required=True)
    s.add_argument("--n", type=int, default=0, help="matched-n subsample size")
    s.add_argument("--r-diff", type=float, default=None, help="measured r on the difference")
    s.add_argument("--r-diff-source", default="")
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_stats)

    j = sub.add_parser("join")
    j.add_argument("--left", required=True)
    j.add_argument("--left-col", type=int, required=True)
    j.add_argument("--right", required=True)
    j.add_argument("--right-col", type=int, required=True)
    j.add_argument("--sample", type=int, default=2_000_000)
    j.add_argument("--out", required=True)
    j.set_defaults(fn=cmd_join)

    ns = ap.parse_args()
    return ns.fn(ns)


if __name__ == "__main__":
    sys.exit(main())
