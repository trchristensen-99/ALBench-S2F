"""Select the acquisition batch by ENSEMBLE DISAGREEMENT over a very large candidate pool.

The rule is uncertainty and it is called uncertainty: it ranks candidates by how much the
members of the base ensemble disagree about them, with no activity term, no diversity term
and no fusion of the two. Nothing here reads an oracle label -- the oracle sees only the
rows this returns, which is what makes a 60M pool affordable at all.

Two things it refuses to do silently:

  SCORE FROM ONE MEMBER. Disagreement across a single model is identically zero, and across
  two it is a scaled absolute difference; both produce a full, plausible batch that is
  really an arbitrary pick. A minimum member count is enforced rather than assumed.

  SELECT FROM PART OF THE POOL. Every cache must cover the whole pool and they must agree
  with each other on its length, so a partial merge cannot quietly become a selection that
  reports the full pool size. `candidates_scored` is stamped beside the pool size.

The disagreement statistic is the standard deviation across members, averaged over the
three cells, computed in float32 from float16 caches because the spread between members is
small relative to the predictions themselves and is exactly where half precision bites.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

BASES = np.array(list("ACGT"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--cache", nargs="+", required=True, help="one merged cache per member")
    ap.add_argument("--select", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min_members", type=int, default=3)
    ap.add_argument(
        "--cell",
        default="mean",
        help="K562|HepG2|SKNSH|mean -- which cell's disagreement is ranked",
    )
    ap.add_argument("--chunk", type=int, default=5_000_000)
    a = ap.parse_args()

    if len(a.cache) < a.min_members:
        raise SystemExit(
            f"{len(a.cache)} member cache(s): disagreement needs at least {a.min_members}. "
            "With one it is identically zero and with two it is a scaled absolute "
            "difference; either way the batch would be arbitrary and would not say so."
        )

    t0 = time.time()
    z = np.load(a.pool, allow_pickle=True, mmap_mode="r")
    codes = z["seq_codes"]
    n = len(codes)
    src_code = np.asarray(z["source_code"])
    src_names = [str(x) for x in np.asarray(z["source_names"])]

    caches = []
    for c in a.cache:
        d = np.load(c, mmap_mode="r")
        if len(d["pred"]) != n:
            raise SystemExit(
                f"{Path(c).name} covers {len(d['pred']):,} rows but the pool has {n:,}; "
                "selecting from a partial cache would report the whole pool's size"
            )
        caches.append(d["pred"])
    print(f"{len(caches)} members over {n:,} candidates", flush=True)

    cidx = None if a.cell == "mean" else ("K562", "HepG2", "SKNSH").index(a.cell)
    unc = np.empty(n, np.float32)
    for s in range(0, n, a.chunk):
        e = min(s + a.chunk, n)
        # float32: the spread between members is small next to the predictions themselves,
        # which is precisely the regime where accumulating in float16 loses the signal.
        P = np.stack([np.asarray(c[s:e], np.float32) for c in caches])
        sd = P.std(0, ddof=1)
        unc[s:e] = sd.mean(1) if cidx is None else sd[:, cidx]
        if (s // a.chunk) % 4 == 0:
            print(f"  {e:,}/{n:,} ({time.time() - t0:.0f}s)", flush=True)

    k = a.select
    if k > n:
        raise SystemExit(f"asked for {k:,} of {n:,} candidates")
    pick = np.argpartition(-unc, k - 1)[:k]
    pick = np.sort(pick[np.argsort(-unc[pick])])

    seqs = np.array(["".join(BASES[row]) for row in np.asarray(codes[pick])], dtype=object)
    counts = np.bincount(src_code[pick], minlength=len(src_names))
    pool_counts = np.bincount(src_code, minlength=len(src_names))
    print(f"\nselected {k:,} of {n:,} in {time.time() - t0:.0f}s")
    print(f"{'source':<24}{'selected':>12}{'share':>9}{'pool share':>12}{'enrichment':>12}")
    comp = {}
    for i, nm in enumerate(src_names):
        sh, ph = counts[i] / k, pool_counts[i] / n
        comp[nm] = {"n": int(counts[i]), "share": float(sh), "pool_share": float(ph)}
        print(f"{nm:<24}{counts[i]:>12,}{sh:>9.3f}{ph:>12.3f}{(sh / ph if ph else 0):>12.2f}")

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        a.out + ".tmp.npz",
        sequences=seqs,
        oracle_labels=np.full(k, np.nan, np.float32),
        source=np.array([src_names[i] for i in src_code[pick]], dtype=object),
        acq_method="uncertainty",
        acq_from=Path(a.pool).name,
        acq_selected=int(k),
        oracle_id="oracle_v3",
        strategy="mixed6_unlabelled",
        seed=0,
    )
    Path(a.out + ".tmp.npz").replace(a.out)
    meta = {
        "method": "uncertainty",
        "statistic": "sd across members, ddof=1, averaged over cells"
        if cidx is None
        else f"sd across members on {a.cell}",
        "members": [Path(c).name for c in a.cache],
        "n_members": len(caches),
        "pool": a.pool,
        "pool_size": int(n),
        "candidates_scored": int(n),
        "capped": False,
        "selected": int(k),
        "seconds": time.time() - t0,
        "uncertainty_selected_mean": float(unc[pick].mean()),
        "uncertainty_pool_mean": float(unc.mean()),
        "realised_composition": comp,
        "labelled": False,
        "note": "labels are NaN by design; only these rows go to the oracle",
    }
    json.dump(meta, open(a.out.replace(".npz", "") + "_meta.json", "w"), indent=1)
    print(
        f"\nmean disagreement: selected {unc[pick].mean():.4f} vs pool {unc.mean():.4f} "
        f"({unc[pick].mean() / max(unc.mean(), 1e-9):.2f}x)"
    )
    print("DONE_RX192_UNCERTAINTY")


if __name__ == "__main__":
    main()
