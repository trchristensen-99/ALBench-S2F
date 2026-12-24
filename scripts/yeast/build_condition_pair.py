"""Join two de Boer carbon-source files into the two-condition corpus source.

WHY THIS EXISTS. `albench/core/paths.py` has told readers for weeks to "rebuild with
scripts/yeast/build_condition_pair.py", and that file did not exist -- the pair TSVs were
made once, by hand, on one filesystem. An asset whose `how_to_get` names a script nobody can
run is a cluster path with extra words, and the whole point of declaring assets here is that
a collaborator without this filesystem can obtain them.

WHAT IT PRODUCES. `sequence<TAB>condition_A<TAB>condition_B`, the inner join on sequence of
two `sequence<TAB>expression` files from GEO GSE104878 (de Boer et al., Nat Biotechnol
38:56-65, 2020). Column order is the order of the two input files, and for the study's pair
that is glucose then glycerol -- `albench.yeast.standard.CONDITIONS`.

    python scripts/yeast/build_condition_pair.py \\
        --a .../Glu.txt.gz --b .../Gly.txt.gz --out .../pair_GluGly.tsv

THREE THINGS THAT ARE NOT OBVIOUS, each measured rather than assumed.

*The join must be exact.* The two libraries were briefed as disjoint random draws. A
320k x 320k sample of the Vaishnav pair already shared 1,501 sequences, which at those rates
implies millions, so a sampled or approximate join silently drops most of the overlap -- and
the overlap is the entire dataset here.

*Identity is the 150 bp window, not the raw row.* About 20% of the de Boer rows carry a
variable region of 107-109 bp rather than 110, and two rows that differ only outside the
80 bp variable region are the same input to a student. `--key window` (the default) joins on
the normalised window; `--key raw` joins on the raw string and is kept only to reproduce a
file built before this script existed.

*Duplicates exist on both sides.* A sequence measured twice in one condition would otherwise
multiply out in the join. Rows after the first for a given key are dropped, and the count is
reported -- not silently averaged, because averaging two rows that disagree hides the
disagreement.
"""

from __future__ import annotations

import argparse
import gzip
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from albench.yeast.encoding import dream_window  # noqa: E402


def _open(p: Path):
    return gzip.open(p, "rt") if p.suffix == ".gz" else open(p)


def read_condition(path: Path, key: str, limit: int | None = None) -> dict[str, tuple[str, str]]:
    """key -> (raw sequence, value as written). First row per key wins."""
    out: dict[str, tuple[str, str]] = {}
    dupes = bad = 0
    with _open(path) as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2 or not parts[0]:
                bad += 1
                continue
            raw = parts[0].strip().upper()
            try:
                float(parts[1])
            except ValueError:
                bad += 1
                continue
            k = raw if key == "raw" else dream_window([raw])[0]
            if k in out:
                dupes += 1
                continue
            out[k] = (raw, parts[1])
            if limit and len(out) >= limit:
                break
    print(f"  {path.name}: {len(out):,} unique keys, {dupes:,} duplicate rows, {bad:,} unparsed")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--a", required=True, help="first condition file (column A; glucose)")
    ap.add_argument("--b", required=True, help="second condition file (column B; glycerol)")
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--key",
        default="window",
        choices=["window", "raw"],
        help="what counts as the same sequence. 'window' is the 150 bp student input and is "
        "the right answer; 'raw' reproduces a file joined on the raw row.",
    )
    ap.add_argument("--limit", type=int, default=0, help="read at most N rows per file (0 = all)")
    a = ap.parse_args()

    pa, pb = Path(a.a), Path(a.b)
    limit = a.limit or None
    print(f"reading {pa}")
    A = read_condition(pa, a.key, limit)
    print(f"reading {pb}")
    B = read_condition(pb, a.key, limit)

    keys = [k for k in A if k in B]
    print(f"  inner join on {a.key}: {len(keys):,} sequences measured in both conditions")
    if not keys:
        raise SystemExit(
            "the two files share no sequence. Check they are the same library (pTpA) and "
            "that --key is not 'raw' for files whose rows differ outside the variable region."
        )

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    with open(tmp, "w") as fh:
        for k in keys:
            raw, va = A[k]
            fh.write(f"{raw}\t{va}\t{B[k][1]}\n")
    tmp.replace(out)
    print(f"wrote {out}  {len(keys):,} rows  (sequence, {pa.stem}, {pb.stem})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
