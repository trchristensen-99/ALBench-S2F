"""Build one large UNLABELLED candidate pool per replicate, for the pool-size ladder.

The existing ladder tops out at 1.8M because every pool was labelled up front, and labelling
is what costs: 10M sequences is about nine hours of oracle time per cell, to produce labels
that are discarded for 98.5% of the rows. No selection rule reads candidate labels, so this
writes the pool without them and only the chosen rows are labelled afterwards.

Replicates vary the GENERATION SEED, which is the thing the current pilots do not vary. The
three pilot banks differ in weights, selections and training seeds, but every arm has always
drawn from the same union build -- so pool-construction variance is unmeasured, and a motif
or ranking result could be a property of that one build.

Nested by construction: the size ladder takes prefixes of one pool, so a bigger rung strictly
contains the smaller ones and the comparison varies only how much there was to choose from.
The reservoirs are interleaved round-robin before truncation, so every prefix carries the
full mixture rather than all of one reservoir followed by all of the next.

    python build_big_pool.py --seed-pool <labelled 300k seed> --n 10000000 --rep 1 --out pool.npz
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

RESERVOIRS = (
    "random",
    "motif_shared_core",
    "motif_ct_enriched",
    "evoaug_paper2023",
    "mutagenesis",
    "zoonomia_orthologs",
)


def generate(strategy: str, n: int, seed: int, tmp: Path) -> np.ndarray:
    out = tmp / f"{strategy}_{seed}.npz"
    cmd = [
        sys.executable,
        "-m",
        "albench.cli",
        "generate",
        "--strategy",
        strategy,
        "--n",
        str(n),
        "--seed",
        str(seed),
        "--out",
        str(out),
    ]
    print("  " + " ".join(cmd[2:]), flush=True)
    subprocess.run(cmd, check=True)
    z = np.load(out, allow_pickle=True)
    s = np.asarray(z["sequences"]).astype(str)
    out.unlink(missing_ok=True)
    return s


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-pool", required=True, help="the labelled corpus trained on so far")
    ap.add_argument("--n", type=int, required=True, help="candidate sequences to generate")
    ap.add_argument(
        "--rep", type=int, required=True, help="replicate index; sets the generation seed"
    )
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    sz = np.load(a.seed_pool, allow_pickle=True)
    seed_seq = np.asarray(sz["sequences"]).astype(str)
    seed_y = np.asarray(sz["oracle_labels"], np.float32)
    print(f"seed corpus: {len(seed_seq):,} labelled sequences")

    per = a.n // len(RESERVOIRS) + 1
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        blocks = [generate(r, per, 100_000 * a.rep + i, tmp) for i, r in enumerate(RESERVOIRS)]

    # Round-robin so every prefix of the candidate block carries the whole mixture.
    k = min(len(b) for b in blocks)
    inter = np.empty(k * len(blocks), dtype=object)
    for i, b in enumerate(blocks):
        inter[i :: len(blocks)] = b[:k]
    src = np.empty(k * len(blocks), dtype=object)
    for i, r in enumerate(RESERVOIRS):
        src[i :: len(RESERVOIRS)] = r

    # Drop anything already in the seed corpus, and any duplicate candidate: both would make
    # a "new" selection a row the student has already trained on.
    seen = set(seed_seq.tolist())
    keep = np.zeros(len(inter), bool)
    for i, s in enumerate(inter):
        if s not in seen:
            seen.add(s)
            keep[i] = True
    inter, src = inter[keep][: a.n], src[keep][: a.n]
    print(
        f"candidates: {len(inter):,} unique and disjoint from the seed "
        f"({keep.size - keep.sum():,} dropped as duplicate or already-seen)"
    )

    seqs = np.concatenate([seed_seq, inter])
    y = np.concatenate([seed_y, np.full(len(inter), np.nan, np.float32)])
    source = np.concatenate([np.full(len(seed_seq), "seed", dtype=object), src])
    np.savez_compressed(
        a.out,
        sequences=seqs.astype(object),
        oracle_labels=y,
        source=source.astype(object),
        strategy="union6_unlabelled",
        seed=a.rep,
        oracle_id="oracle_v3",
    )
    print(
        f"-> {a.out}: {len(seqs):,} rows ({len(seed_seq):,} labelled seed + {len(inter):,} unlabelled candidates)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
