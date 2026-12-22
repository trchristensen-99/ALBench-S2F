"""How much of each reservoir's candidate pool is NOT already in the 639k measured base?

WHY this is the first thing to check on a +100k arm: the base IS the Gosai library, and the
`genomic` reservoir draws from that same library, so a 100k genomic batch can be 100%
sequences the student already has. That is not new data -- it reweights rows the corpus
already contains -- and nothing downstream distinguishes it from a real acquisition. The
build step caught it on the selected rows; this measures the ceiling, which is the number
that says whether a non-duplicate genomic arm is possible at all.

A synthetic reservoir has no such ceiling, so the contrast is the point.
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--base", default="/grid/koo/home/christen/nov25_extra/outputs/mc180/mc180_data.npz"
    )
    ap.add_argument("--pools", nargs="+", required=True)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    z = np.load(a.base, allow_pickle=True)
    base = {str(s) for s in np.asarray(z["train_seqs"], dtype=object)}
    held = {
        split: {str(s) for s in np.asarray(z[split], dtype=object)}
        for split in ("val_seqs", "testall_seqs")
    }
    print(f"base train {len(base):,} unique sequences\n")
    print(f"{'pool':<58}{'n':>9}{'unique':>9}{'in base':>10}{'%':>8}{'in val/test':>13}")

    rows = []
    for pat in a.pools:
        for p in sorted(glob.glob(pat)):
            s = np.load(p, allow_pickle=True)
            seqs = [str(x) for x in np.asarray(s["sequences"], dtype=object)]
            u = set(seqs)
            inb = len(u & base)
            leak = {k: len(u & v) for k, v in held.items()}
            rows.append(
                {
                    "pool": os.path.basename(p),
                    "n": len(seqs),
                    "unique": len(u),
                    "in_base": inb,
                    "frac_in_base": inb / max(len(u), 1),
                    "novel": len(u) - inb,
                    "in_val": leak["val_seqs"],
                    "in_testall": leak["testall_seqs"],
                }
            )
            r = rows[-1]
            print(
                f"{r['pool'][:57]:<58}{r['n']:>9,}{r['unique']:>9,}{r['in_base']:>10,}"
                f"{r['frac_in_base']:>8.1%}{r['in_val'] + r['in_testall']:>13,}"
            )
    print("\nnovel = unique sequences the 639k base does not already contain; it is the ceiling")
    print("on what the reservoir can add to THIS corpus, whatever rule selects from it.")
    if a.out:
        json.dump(rows, open(a.out, "w"), indent=1)
        print(f"wrote {a.out}")
    print("DONE_RX190_OVERLAP")


if __name__ == "__main__":
    main()
