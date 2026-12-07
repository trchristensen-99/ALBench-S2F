"""Build a candidate pool of a named reservoir COMPOSITION at a named size.

The pool-size ladder and the composition of what it offers are two different variables, and
ps119 could not tell them apart: its pools were a fixed equal six-way mixture, so growing one
also changed the mixture the rule ended up selecting (random 26.0% -> 45.7% of the chosen
batch). This writes a pool where composition is set explicitly and size is set separately, so
the two can be crossed.

Candidates are taken as a PREFIX of each source's stream inside the replicate's 10M pool, so
a larger size strictly contains a smaller one at the same composition, and two compositions at
the same size share whatever sources they have in common. Both properties matter: without them
a cell differs from its neighbour in the draw as well as in the variable.

Candidates are unlabelled by construction -- only the rows a rule actually selects are worth
sending to the oracle -- so the seed prefix carries real labels and the rest are NaN.

    python build_mix_pool.py --big big10M_rep1.npz --seed-n 30000 --size 300000 \
        --sources random,mutagenesis --out mix.npz
"""

from __future__ import annotations

import argparse
import collections
from pathlib import Path

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--big", required=True, help="a big10M_rep*.npz pool")
    ap.add_argument("--seed-n", type=int, required=True, help="labelled rows kept as the seed")
    ap.add_argument("--size", type=int, required=True, help="unlabelled candidates to offer")
    ap.add_argument(
        "--sources", required=True, help="comma-separated reservoir names, equal share each"
    )
    ap.add_argument(
        "--weights",
        default="",
        help="comma-separated shares matching --sources, normalised; default is equal. "
        "Which reservoirs are present and in what proportion are different questions, and "
        "the second one needs this.",
    )
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    want = [s for s in a.sources.split(",") if s]
    z = np.load(a.big, allow_pickle=True)
    seq = np.asarray(z["sequences"], dtype=object)
    lab = np.asarray(z["oracle_labels"], np.float32)
    src = np.asarray(z["source"], dtype=object)

    seed_idx = np.arange(a.seed_n)
    if not np.isfinite(lab[seed_idx]).all():
        raise SystemExit(f"{a.big}: the first {a.seed_n:,} rows are not all labelled")

    cand = np.arange(a.seed_n, len(seq))
    pool_src = src[cand]
    unknown = set(want) - set(np.unique(pool_src).tolist())
    if unknown:
        raise SystemExit(f"no such reservoir in this pool: {sorted(unknown)}")

    if a.weights:
        w = [float(x) for x in a.weights.split(",")]
        if len(w) != len(want) or min(w) < 0 or sum(w) <= 0:
            raise SystemExit(f"--weights needs {len(want)} non-negative numbers, got {a.weights!r}")
        w = [x / sum(w) for x in w]
    else:
        w = [1.0 / len(want)] * len(want)

    # Largest-remainder apportionment, so the pool is exactly --size rather than a few rows
    # short, and the shortfall never lands silently on one reservoir.
    raw = [x * a.size for x in w]
    counts = [int(r) for r in raw]
    for i in sorted(range(len(want)), key=lambda i: raw[i] - counts[i], reverse=True)[
        : a.size - sum(counts)
    ]:
        counts[i] += 1

    take = []
    for i, name in enumerate(want):
        n_i = counts[i]
        have = cand[pool_src == name]
        if len(have) < n_i:
            raise SystemExit(
                f"{name} holds {len(have):,} candidates, short of the {n_i:,} a "
                f"{len(want)}-way split of {a.size:,} needs"
            )
        take.append(have[:n_i])
    idx = np.concatenate([seed_idx, *take])

    y = lab[idx].copy()
    y[a.seed_n :] = np.nan
    c = collections.Counter(src[idx[a.seed_n :]])
    n = len(idx) - a.seed_n
    print(f"{Path(a.out).name}: {a.seed_n:,} labelled seed + {n:,} candidates")
    print("  " + "  ".join(f"{k}:{100 * v / n:.1f}%" for k, v in sorted(c.items())))

    np.savez_compressed(
        a.out,
        sequences=seq[idx],
        oracle_labels=y,
        source=src[idx],
        # Stamped so a cached pool can never be mistaken for a different cell of the grid.
        composition=np.array(",".join(want)),
        # The realised counts, not the requested shares: a cached pool whose provenance is
        # only "what we asked for" has burnt this codebase before.
        weights=np.array(",".join(f"{c}" for c in counts)),
        pool_size=np.array(a.size),
        seed_n=np.array(a.seed_n),
        strategy=str(z.get("strategy", "")),
        seed=int(z["seed"]),
        oracle_id="oracle_v3",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
