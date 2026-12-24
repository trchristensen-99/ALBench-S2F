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

`--b` is the side held in memory, so pass the smaller file there.

THREE THINGS THAT ARE NOT OBVIOUS, each measured rather than assumed.

*The join must be exact.* The two libraries were briefed as disjoint random draws. A
320k x 320k sample of the Vaishnav pair already shared 1,501 sequences, which at those rates
implies millions, so a sampled or approximate join silently drops most of the overlap -- and
the overlap is the entire dataset here.

*Identity is the normalised VARIABLE REGION, not the raw row.* About 20% of the de Boer rows
carry a variable region of 107-109 bp rather than 110, and two rows that differ only outside
the 80 bp window are the same input to a student. The variable region determines the 150 bp
window, so keying on it is the same identity and uses half the memory. `--key raw` joins on
the raw string and is kept only to reproduce a file built before this script existed.

*Duplicates exist on both sides.* A sequence measured twice in one condition would otherwise
multiply out in the join. Rows after the first for a given key are dropped, and the count is
reported -- not silently averaged, because averaging two rows that disagree hides the
disagreement.

MEMORY. The smaller file is held in a dict and the larger one is STREAMED past it, because
the larger file does not fit: `Glu.txt.gz` is 926 MB compressed and tens of millions of rows.
Expect roughly 3-5 GB of resident memory for the glycerol side; ask a job for 32 GB and it
will not be close. The output is written as the stream is read, so the join size does not add
to it.
"""

from __future__ import annotations

import argparse
import gzip
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from albench.yeast.encoding import variable_region  # noqa: E402


def _open(p: Path):
    return gzip.open(p, "rt") if p.suffix == ".gz" else open(p)


def _rows(path: Path, key: str, limit: int | None = None):
    """Yield (key, raw sequence, value as written) for each parsable row."""
    n = 0
    with _open(path) as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2 or not parts[0]:
                continue
            raw = parts[0].strip().upper()
            try:
                float(parts[1])
            except ValueError:
                continue
            yield (raw if key == "raw" else variable_region([raw])[0]), raw, parts[1]
            n += 1
            if limit and n >= limit:
                return


def index_condition(path: Path, key: str, limit: int | None = None) -> dict[str, str]:
    """key -> value as written, first row per key. The side held in memory.

    Duplicates that AGREE and duplicates that DISAGREE are counted separately, because only
    the second kind makes the output depend on which row you keep. Measured on the real
    files: rebuilding `pair_GluGly.tsv` this way reproduces 1,011,314 of 1,013,119 rows
    exactly and differs on 1,805 (0.18%), every one of them a key the source file gives two
    different values for. That is a property of the data, not of the join, and it is reported
    rather than averaged away -- averaging two rows that disagree hides the disagreement.
    """
    out: dict[str, str] = {}
    same = differ = 0
    for k, _raw, v in _rows(path, key, limit):
        if k in out:
            if out[k] == v:
                same += 1
            else:
                differ += 1
            continue
        out[k] = v
    print(
        f"  {path.name}: {len(out):,} unique keys; duplicate rows {same:,} identical, "
        f"{differ:,} DISAGREEING (first kept -- these are what makes a join order-dependent)"
    )
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--a", required=True, help="first condition file (column A; glucose)")
    ap.add_argument("--b", required=True, help="second condition file (column B; glycerol)")
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--key",
        default="variable",
        choices=["variable", "raw"],
        help="what counts as the same sequence. 'variable' is the normalised 80 bp variable "
        "region, which determines the 150 bp student input and is the right answer; 'raw' "
        "joins on the raw row and is kept only to reproduce an older file.",
    )
    ap.add_argument("--limit", type=int, default=0, help="read at most N rows per file (0 = all)")
    a = ap.parse_args()

    pa, pb = Path(a.a), Path(a.b)
    limit = a.limit or None
    # The SECOND file is the one held in memory, so pass the smaller one as --b. The glucose
    # file is 926 MB compressed and does not fit in any sensible job.
    print(f"indexing {pb} (held in memory)")
    B = index_condition(pb, a.key, limit)
    if not B:
        raise SystemExit(f"{pb} yielded no parsable rows")

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    print(f"streaming {pa} past it")
    seen: dict[str, str] = {}
    n = same = differ = 0
    with open(tmp, "w") as fh:
        for k, raw, va in _rows(pa, a.key, limit):
            vb = B.get(k)
            if vb is None:
                continue
            if k in seen:
                if seen[k] == va:
                    same += 1
                else:
                    differ += 1
                continue
            seen[k] = va
            fh.write(f"{raw}\t{va}\t{vb}\n")
            n += 1
    if not n:
        tmp.unlink(missing_ok=True)
        raise SystemExit(
            "the two files share no sequence. Check they are the same library (pTpA) and "
            "that --key is not 'raw' for files whose rows differ outside the variable region."
        )
    tmp.replace(out)
    print(
        f"wrote {out}  {n:,} rows measured in both conditions; on the streamed side "
        f"{same:,} duplicate keys agreed and {differ:,} DISAGREED (first kept)  "
        f"columns: sequence, {pa.stem}, {pb.stem}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
