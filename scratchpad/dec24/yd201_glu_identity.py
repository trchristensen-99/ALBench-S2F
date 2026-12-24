"""Is Vaishnav's "complex media Glu" the same measurement as our "Glu", or a different one?

docs/YEAST_HANDOFF.md 2.2 warns that the two files share the label `Glu` and are
"different experiments on a different axis", and uses that to justify not pooling them.
That warning was written from the file names. Now that `Glu.txt.gz` is known by byte
identity to be GSE104878's `pTpA_ALL.shuffled` -- the de Boer pTpA library, the same
library Vaishnav 2022 built on -- the warning needs a measurement rather than a name.

Sequence overlap settles it. Two independent libraries of random 80-mers share
essentially nothing; a re-release of the same measurement shares nearly everything, and
then the expression values can be compared directly on the shared rows.

This reads a bounded sample of each file (the de Boer files are shuffled, so a prefix is
an unbiased sample) and reports overlap and, on the overlap, the correlation and the
fraction of values that agree exactly.

Run under sbatch; it reads multi-GB files.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np


def read_pairs(path: Path, limit: int) -> dict[str, float]:
    op = gzip.open if path.suffix == ".gz" else open
    out: dict[str, float] = {}
    with op(path, "rt") as fh:  # type: ignore[operator]
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) < 2:
                continue
            try:
                out[p[0].strip().upper()] = float(p[1])
            except ValueError:
                continue
            if limit and len(out) >= limit:
                break
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours", required=True, help="yeast_deboer/Glu.txt.gz")
    ap.add_argument(
        "--theirs", required=True, help="vaishnav2022/complex_media_training_data_Glu.txt"
    )
    ap.add_argument("--limit", type=int, default=3_000_000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    ours = read_pairs(Path(a.ours), a.limit)
    theirs = read_pairs(Path(a.theirs), a.limit)
    shared = sorted(set(ours) & set(theirs))
    rep = {
        "ours": {"path": a.ours, "rows_read": len(ours)},
        "theirs": {"path": a.theirs, "rows_read": len(theirs)},
        "shared_sequences": len(shared),
        "shared_frac_of_smaller": len(shared) / max(1, min(len(ours), len(theirs))),
    }
    if shared:
        x = np.array([ours[s] for s in shared], np.float64)
        y = np.array([theirs[s] for s in shared], np.float64)
        rep["on_shared"] = {
            "pearson": float(np.corrcoef(x, y)[0, 1]) if x.std() and y.std() else None,
            "frac_identical_value": float(np.mean(np.abs(x - y) < 1e-9)),
            "ours_mean_sd": [float(x.mean()), float(x.std())],
            "theirs_mean_sd": [float(y.mean()), float(y.std())],
        }
    # Do their rows carry the same construct context as ours?
    emb5, emb3 = "TGCATTTTTTTCACATC", "GGTTACGGCTGTT"
    sample = list(theirs)[:200000]
    rep["theirs_context"] = {
        "frac_starts_with_dream_5p": float(np.mean([s.startswith(emb5) for s in sample])),
        "frac_ends_with_dream_3p": float(np.mean([s.endswith(emb3) for s in sample])),
        "median_len": int(np.median([len(s) for s in sample])),
    }
    Path(a.out).write_text(json.dumps(rep, indent=2))
    json.dump(rep, sys.stdout, indent=2)
    print()


if __name__ == "__main__":
    main()
