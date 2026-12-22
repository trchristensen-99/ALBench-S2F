"""Does the 600k ref+alt corpus survive the arch loop's own loader? Measure, don't assume."""

from __future__ import annotations

import resource
from collections import Counter

import numpy as np
from scaling_hp_search import load_chr_train_pool

from albench.arch_search.flank_context import wide_onehot

POOL = (
    "/grid/wsbs/home_norepl/christen/ALBench-S2F/outputs/chr_split_cache/chr_train_all_alleles.npz"
)

for D in (600_000,):
    tr_s, tr_y, va_s, va_y = load_chr_train_pool(
        D, ref_only=True, val_frac=0.1, seed=0, reservoir_cache=POOL, chr_val=True
    )
    y = np.asarray(tr_y, np.float32)
    print(f"D={D}: train={len(tr_s):,} val={len(va_s):,} ycols={1 if y.ndim == 1 else y.shape[1]}")
    lens = Counter(len(s) for s in tr_s)
    print("  insert lengths:", dict(sorted(lens.items())[:5]), "n_distinct=", len(lens))
    print(f"  label mu={y.mean():.4f} sd={y.std():.4f} finite={np.isfinite(y).mean():.6f}")
    vy = np.asarray(va_y, np.float32)
    print(f"  val mu={vy.mean():.4f} sd={vy.std():.4f}")
    print(f"  duplicate train sequences: {len(tr_s) - len(set(tr_s)):,}")
    print(f"  train/val sequence overlap: {len(set(tr_s) & set(va_s)):,}")
    X = wide_onehot(tr_s[:50_000], 30)
    print(
        f"  wide_onehot(50k, margin=30) -> {X.shape} {X.dtype}; "
        f"full-size estimate {X.nbytes / 50_000 * len(tr_s) / 1e9:.2f} GB"
    )

# Nesting: is the 600k prefix a superset of the 300k one the archive already searched?
a, *_ = load_chr_train_pool(
    300_000, ref_only=True, val_frac=0.1, seed=0, reservoir_cache=POOL, chr_val=True
)
b, *_ = load_chr_train_pool(
    600_000, ref_only=True, val_frac=0.1, seed=0, reservoir_cache=POOL, chr_val=True
)
print(
    f"nested: {len(set(a) - set(b)):,} of {len(a):,} rows at 300k are absent from the 600k prefix"
)
print(f"peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB")
