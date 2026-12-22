"""Concatenate the labelled shards back into one 639,279-row multi-condition 600k pool.

The merge is only a concatenation if the shards are in order and complete, so that is checked
against the source file sequence by sequence rather than assumed from the file names. The
agreement between the new K562 column and the stored oracle_labels the single-condition cells
train on is measured and stamped, because a quiet disagreement there would make the two
families of 600k cells incomparable without anything in either one saying so.
"""

from __future__ import annotations

import json
import os
import socket
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

SRC = Path(
    "/grid/wsbs/home_norepl/christen/ALBench-S2F/outputs/chr_split_cache/chr_train_all_alleles.npz"
)
D = Path("/grid/koo/home/christen/nov25_extra/pools_multicell/ar190_600k")
OUT = D / "chr_train_all_alleles.multicell.npz"
CELLS = ("k562", "hepg2")

shards = sorted(D.glob("shard*.multicell.npz"), key=lambda p: int(p.stem[5]))
assert shards, f"no labelled shards in {D}"
zs = [np.load(p, allow_pickle=True) for p in shards]
print(f"{len(shards)} shards: {[p.name for p in shards]}")

src = np.load(SRC, allow_pickle=True)
src_seqs = np.asarray([str(s) for s in src["sequences"]], dtype=object)

seqs = np.concatenate([np.asarray([str(s) for s in z["sequences"]], dtype=object) for z in zs])
assert len(seqs) == len(src_seqs), (
    f"{len(seqs):,} merged rows against {len(src_seqs):,} source rows"
)
mism = int((seqs != src_seqs).sum())
assert mism == 0, f"{mism:,} rows are not in source order -- the merge is not a concatenation"
print(f"order verified against {SRC.name}: {len(seqs):,} rows, 0 mismatches")

out: dict[str, np.ndarray] = {"sequences": seqs}
for key in zs[0].files:
    if key in ("sequences", "provenance"):
        continue
    arrs = [np.asarray(z[key]) for z in zs]
    if arrs[0].ndim == 2:  # (10, n) per-fold matrices
        out[key] = np.concatenate(arrs, axis=1)
    elif arrs[0].ndim == 1:
        out[key] = np.concatenate(arrs)
    else:
        out[key] = arrs[0]
    print(f"  {key}: {out[key].shape} {out[key].dtype}")

out["oracle_labels"] = np.asarray(src["oracle_labels"], np.float32)
out["real_labels"] = np.asarray(src["real_labels"], np.float32)
out["diff_label"] = (out["k562_label"] - out["hepg2_label"]).astype(np.float32)
out["oracle_id"] = np.asarray("oracle_v3")
out["strategy"] = np.asarray("chr_train_all_alleles")
out["seed"] = np.asarray(0)

checks = {}
a = out["k562_label"].astype(np.float64)
b = out["oracle_labels"].astype(np.float64)
fin = np.isfinite(a) & np.isfinite(b)
checks["k562_vs_stored_oracle_labels"] = {
    "pearson": float(np.corrcoef(a[fin], b[fin])[0, 1]),
    "mean_abs_diff": float(np.abs(a[fin] - b[fin]).mean()),
    "n_finite": int(fin.sum()),
}
for c in CELLS:
    v = out[f"{c}_label"].astype(np.float64)
    checks[c] = {
        "mean": float(np.nanmean(v)),
        "sd": float(np.nanstd(v)),
        "finite_frac": float(np.isfinite(v).mean()),
    }
for i, c1 in enumerate(CELLS):
    for c2 in CELLS[i + 1 :]:
        x, y = out[f"{c1}_label"].astype(np.float64), out[f"{c2}_label"].astype(np.float64)
        f = np.isfinite(x) & np.isfinite(y)
        checks[f"r_{c1}_{c2}"] = float(np.corrcoef(x[f], y[f])[0, 1])
print(json.dumps(checks, indent=2))

out["provenance"] = np.asarray(
    json.dumps(
        {
            "script": "scratchpad/dec22/ar190_merge_pool.py",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "host": socket.gethostname(),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "source": str(SRC),
            "shards": [p.name for p in shards],
            "cells": list(CELLS),
            "mode": "ensemble",
            "why_ensemble": "every stored training-pool label in this project is the 10-fold ensemble "
            "mean, including the oracle_labels column the single-condition 600k cells "
            "train on; oof routing on the new columns alone would offset the K562 "
            "column against its neighbours and land in their difference",
            "shard_provenance": [
                json.loads(str(z["provenance"])) if "provenance" in z.files else None for z in zs
            ],
            "checks": checks,
        }
    )
)

# np.savez_compressed APPENDS ".npz" unless the name already ends in it, so a temp path of
# "....npz.tmp" is written as "....npz.tmp.npz" and the rename below then fails on a file
# that was never created -- after all the labelling work is already done.
tmp = OUT.with_name(OUT.stem + ".tmp.npz")
np.savez_compressed(tmp, **out)
tmp.replace(OUT)
print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")

# The single-condition 600k pool, and the reason it has to exist.
#
# chr_train_all_alleles.npz carries an oracle_labels column that is NOT the one the archive
# searched on. Measured by joining on sequence: the K562 ensemble recomputed here reproduces
# grid_pools/k562_nested/genomic_d300000.npz exactly -- r = 1.000000, mean|diff| = 0.0000 over
# the 76,574 rows they share -- while that same stamped pool disagrees with the corpus's
# stored column at r = 0.9645, mean|diff| = 0.2035 over all 300,000 shared rows. The corpus
# file predates the oracle_v3 checkpoints by four months and carries no oracle_id, so the
# stamp guard that exists for exactly this never fired (HP_ALLOW_UNSTAMPED).
#
# Training the 600k cells on that column would have put them on a different target from every
# cell they are to be compared with, and nothing in their output would have said so: the runs
# succeed and the numbers look ordinary. So the single-condition pool is written here from the
# recomputed oracle_v3 ensemble, stamped, and the cells point at it.
SINGLE = D / "chr_train_all_alleles.v3.npz"
single = {
    "sequences": seqs,
    "oracle_labels": out["k562_label"].astype(np.float32),
    "real_labels": out["real_labels"],
    "legacy_oracle_labels": out["oracle_labels"],
    "oracle_id": np.asarray("oracle_v3"),
    "strategy": np.asarray("chr_train_all_alleles"),
    "seed": np.asarray(0),
    "provenance": out["provenance"],
}
tmp = SINGLE.with_name(SINGLE.stem + ".tmp.npz")
np.savez_compressed(tmp, **single)
tmp.replace(SINGLE)
print(
    f"wrote {SINGLE} ({SINGLE.stat().st_size / 1e6:.1f} MB); oracle_labels is the "
    f"oracle_v3 ensemble, the corpus's own column is kept as legacy_oracle_labels "
    f"(they agree at r={checks['k562_vs_stored_oracle_labels']['pearson']:.4f})"
)
