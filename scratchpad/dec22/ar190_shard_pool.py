"""Split the 639,279-row ref+alt corpus into shards for multi-condition labelling.

Why shard at all: label_pool_multicell.py has no resume, so one 639k job that is preempted at
hour five has produced nothing. A shard that finishes is kept, and a re-run skips it (the
script refuses to overwrite an existing output), so the work survives preemption. Order is
preserved exactly so the merge is a concatenation and not a join.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

SRC = Path(
    "/grid/wsbs/home_norepl/christen/ALBench-S2F/outputs/chr_split_cache/chr_train_all_alleles.npz"
)
OUT = Path("/grid/koo/home/christen/nov25_extra/pools_multicell/ar190_600k")
N_SHARDS = int(sys.argv[1]) if len(sys.argv) > 1 else 4

OUT.mkdir(parents=True, exist_ok=True)
z = np.load(SRC, allow_pickle=True)
seqs = np.asarray(z["sequences"], dtype=object)
lab = np.asarray(z["oracle_labels"], np.float32)
real = np.asarray(z["real_labels"], np.float32)
n = len(seqs)
bounds = np.linspace(0, n, N_SHARDS + 1).astype(int)
for k in range(N_SHARDS):
    lo, hi = bounds[k], bounds[k + 1]
    p = OUT / f"shard{k}.npz"
    np.savez_compressed(p, sequences=seqs[lo:hi], oracle_labels=lab[lo:hi], real_labels=real[lo:hi])
    print(f"{p.name}: rows {lo}-{hi} ({hi - lo:,})")
print(f"total {n:,} rows into {N_SHARDS} shards")
