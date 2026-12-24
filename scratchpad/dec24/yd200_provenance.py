"""What are the yeast condition files, really? Evidence, not recollection.

docs/YEAST_HANDOFF.md attributed the glucose/glycerol condition pair to the DREAM 2022
release (Zenodo 10633252). That release is SINGLE-condition -- it ships one expression
column -- so it cannot be the source of a three-carbon-source pair, and an attribution that
cannot be true is worse than none.

This prints the evidence needed to attribute the files correctly, and nothing else:

  * byte size and the md5 of the first 256 KiB of each ``*.txt.gz``, to be compared with the
    GEO supplementary files fetched independently. A gzip stream is a byte stream: if the
    first 256 KiB hash equal and the total sizes are equal, it is the same file, and no
    amount of "I remember downloading it from X" outranks that.
  * the first rows and the column count of a ``*.txt.gz``, so the format is on the record.
  * row counts and the overlap between the per-condition files and ``pair_GluGly.tsv``, to
    show the pair really is an inner join of two of them and not an independent download.
  * whether the pair's sequences carry the DREAM row context (the 17 bp of 5' flank and
    13 bp of 3' flank that ``data/yeast.py`` documents), because that decides whether a
    yeast student can read a pair row with the same encoder it reads a DREAM row with.

Run under sbatch (``yd200_provenance.sbatch``); it reads multi-GB files.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path

HEAD_BYTES = 256 * 1024

# data/yeast.py: every DREAM row starts with these 17 bases and ends with these 13.
EMB5 = "GCTAGCAGGAATGATGCAAAAGGTTCCCGATTCGAACTGCATTTTTTTCACATC"[37:54]
EMB3 = "GGTTACGGCTGTTTCTTAATTAAAAAAAGATAGAAAACATTAGGAGTGTAACACAAGACTTTCGGATCCTGAGCAGGCAAGATAAACGA"[
    :13
]


def head_md5(path: Path, n: int = HEAD_BYTES) -> dict:
    with open(path, "rb") as fh:
        blob = fh.read(n)
    return {
        "name": path.name,
        "bytes": path.stat().st_size,
        "head_bytes": len(blob),
        "head_md5": hashlib.md5(blob).hexdigest(),
    }


def peek_gz(path: Path, n_rows: int = 3) -> dict:
    rows = []
    with gzip.open(path, "rt") as fh:
        for _ in range(n_rows):
            line = fh.readline()
            if not line:
                break
            rows.append(line.rstrip("\n"))
    return {"name": path.name, "first_rows": rows, "n_cols": [len(r.split("\t")) for r in rows]}


def seqs_of_gz(path: Path, limit: int | None) -> dict[str, float]:
    """sequence -> value, from a two-column `seq<TAB>value` gz."""
    out: dict[str, float] = {}
    with gzip.open(path, "rt") as fh:
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) < 2:
                continue
            try:
                out[p[0]] = float(p[1])
            except ValueError:
                continue
            if limit and len(out) >= limit:
                break
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="directory holding Glu/Gly/Gal and pair_*.tsv")
    ap.add_argument(
        "--join-limit",
        type=int,
        default=4_000_000,
        help="rows read from each per-condition file for the join check (0 = all)",
    )
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = Path(a.dir)
    rep: dict = {"dir": str(d)}

    rep["gz"] = [
        head_md5(d / f"{c}.txt.gz") for c in ("Glu", "Gly", "Gal") if (d / f"{c}.txt.gz").exists()
    ]
    rep["gz_peek"] = [
        peek_gz(d / f"{c}.txt.gz") for c in ("Glu", "Gly", "Gal") if (d / f"{c}.txt.gz").exists()
    ]

    pair = d / "pair_GluGly.tsv"
    n_pair, ctx5, ctx3, lens = 0, 0, 0, {}
    first = []
    if pair.exists():
        with open(pair) as fh:
            for line in fh:
                p = line.rstrip("\n").split("\t")
                if len(p) < 3:
                    continue
                n_pair += 1
                if n_pair <= 3:
                    first.append(p)
                s = p[0]
                lens[len(s)] = lens.get(len(s), 0) + 1
                ctx5 += s.startswith(EMB5)
                ctx3 += s.endswith(EMB3)
        rep["pair_GluGly"] = {
            "rows": n_pair,
            "first_rows": first,
            "length_histogram_top5": sorted(lens.items(), key=lambda kv: -kv[1])[:5],
            "frac_starts_with_dream_5p_17bp": ctx5 / max(1, n_pair),
            "frac_ends_with_dream_3p_13bp": ctx3 / max(1, n_pair),
        }

    lim = a.join_limit or None
    glu = seqs_of_gz(d / "Glu.txt.gz", lim)
    gly = seqs_of_gz(d / "Gly.txt.gz", lim)
    inter = set(glu) & set(gly)
    rep["join_check"] = {
        "glu_rows_read": len(glu),
        "gly_rows_read": len(gly),
        "intersection": len(inter),
        "note": "pair_GluGly.tsv should be the inner join of the full files on sequence",
    }
    if pair.exists() and inter:
        # Do the pair's own rows carry the two per-condition values, unchanged?
        agree = checked = 0
        with open(pair) as fh:
            for line in fh:
                p = line.rstrip("\n").split("\t")
                if len(p) < 3 or p[0] not in inter:
                    continue
                checked += 1
                agree += abs(float(p[1]) - glu[p[0]]) < 1e-6 and abs(float(p[2]) - gly[p[0]]) < 1e-6
                if checked >= 20000:
                    break
        rep["join_check"]["pair_rows_checked"] = checked
        rep["join_check"]["pair_rows_matching_source_values"] = agree

    Path(a.out).write_text(json.dumps(rep, indent=2))
    json.dump(rep, sys.stdout, indent=2)
    print()


if __name__ == "__main__":
    main()
