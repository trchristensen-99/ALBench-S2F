"""Reference/alternate pairs with measured per-cell effects, for the auxiliary delta loss.

Table S2 carries both alleles of each tested variant as separate rows, distinguished by a
field in the ID (``chr:pos:ref:alt:R|A:window``). Pairing them recovers a measured effect per
cell, which is the supervision signal a model needs if it is to predict variant effects
rather than merely predict activity well on both alleles.

THE CONTAMINATION RULE. ``test_snv_pairs.tsv`` is an eval set. Any pair sharing a sequence
with it is dropped here, and the output records ``test_excluded`` so the trainer can refuse a
file that did not do this. Training on the pairs that the SNV endpoint is scored on would
make that endpoint measure itself, and the failure would look like a strong result.

    python build_snv_pairs.py --table TABLE_S2.txt --exclude test_snv_pairs.tsv --out pairs.npz
"""

from __future__ import annotations

import argparse
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ID_RE = re.compile(
    r"^(?P<chrom>[^:]+):(?P<pos>\d+):(?P<ref>[^:]*):(?P<alt>[^:]*):(?P<allele>[RA]):(?P<win>.+)$"
)
CELLS = ("K562", "HepG2")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument(
        "--exclude", required=True, help="the SNV eval set whose sequences must not appear"
    )
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    ex = pd.read_csv(a.exclude, sep="\t", usecols=["sequence_ref", "sequence_alt"])
    banned = set(ex["sequence_ref"].astype(str).str[:200]) | set(
        ex["sequence_alt"].astype(str).str[:200]
    )
    print(f"eval pairs to exclude: {len(ex):,} rows, {len(banned):,} distinct sequences")

    cols = ["IDs", "sequence"] + [f"{c}_log2FC" for c in CELLS]
    groups: dict[str, dict] = defaultdict(dict)
    n_rows = 0
    for chunk in pd.read_csv(a.table, sep="\t", usecols=cols, chunksize=200_000, low_memory=False):
        n_rows += len(chunk)
        # Named access, not positional: usecols does not reorder columns to match the list
        # it was given, so unpacking the tuple put the sequence where a float was expected.
        for row in chunk.itertuples(index=False):
            m = ID_RE.match(str(row.IDs))
            if not m:
                continue
            key = f"{m['chrom']}:{m['pos']}:{m['ref']}:{m['alt']}:{m['win']}"
            groups[key][m["allele"]] = (
                str(row.sequence)[:200],
                float(getattr(row, "K562_log2FC")),
                float(getattr(row, "HepG2_log2FC")),
            )
    print(f"scanned {n_rows:,} rows, {len(groups):,} variant/window keys")

    ref, alt, delta = [], [], []
    dropped_excluded = dropped_incomplete = dropped_nan = 0
    for g in groups.values():
        if "R" not in g or "A" not in g:
            dropped_incomplete += 1
            continue
        (rs, rk, rh), (as_, ak, ah) = g["R"], g["A"]
        if rs in banned or as_ in banned:
            dropped_excluded += 1
            continue
        d = [ak - rk, ah - rh]
        if not all(np.isfinite(d)):
            dropped_nan += 1
            continue
        ref.append(rs)
        alt.append(as_)
        delta.append(d)
    delta = np.asarray(delta, np.float32)
    print(
        f"pairs kept {len(ref):,} | dropped: {dropped_incomplete:,} incomplete, "
        f"{dropped_excluded:,} in the eval set, {dropped_nan:,} non-finite"
    )
    if len(ref):
        print(
            f"  K562 effect: sd {delta[:, 0].std():.3f}, |d|>1 in {100 * (np.abs(delta[:, 0]) > 1).mean():.1f}%"
        )
        print(f"  between-cell effect difference: sd {(delta[:, 0] - delta[:, 1]).std():.3f}")

    np.savez_compressed(
        a.out,
        ref=np.array(ref, dtype=object),
        alt=np.array(alt, dtype=object),
        delta=delta,
        cells=np.array(CELLS),
        test_excluded=True,
        source=str(Path(a.table).name),
    )
    print(f"-> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
