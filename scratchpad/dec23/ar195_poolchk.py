"""Does each candidate multi-condition pool survive the arch loop's OWN loader, two columns
for TRAIN and for VALIDATION?

The multi-condition path died for a week because load_chr_train_pool stacked two label
columns for training and returned a one-column validation set; the error named the val-set
size, so it read as a bad proposal. The loop now guards both, but a guard that fires at
minute three of a cell still wastes the slot. Check every pool before the wave, from the
loader the cells actually call, not from the npz keys.
"""

from __future__ import annotations

import sys

import numpy as np
from scaling_hp_search import load_chr_train_pool


def cols(y) -> int:
    a = np.asarray(y, np.float32)
    return 1 if a.ndim == 1 else int(a.shape[1])


ok = True
for spec in sys.argv[1:]:
    path, D, want = spec.split("|")
    D, want = int(D), int(want)
    try:
        tr_s, tr_y, va_s, va_y = load_chr_train_pool(
            D, ref_only=True, val_frac=0.1, seed=0, reservoir_cache=path, chr_val=True
        )
    except Exception as e:  # a pool that cannot load is a pool the wave must not be given
        print(f"FAIL {path} D={D}: {type(e).__name__}: {e}")
        ok = False
        continue
    tc, vc = cols(tr_y), cols(va_y)
    ty, vy = np.asarray(tr_y, np.float32), np.asarray(va_y, np.float32)
    tag = "OK  " if (tc == want and vc == want) else "FAIL"
    if tc != want or vc != want:
        ok = False
    print(
        f"{tag} {path.rsplit('/', 1)[-1]} D={D}: train={len(tr_s):,} cols={tc} "
        f"val={len(va_s):,} valcols={vc} (wanted n_out={want})"
    )
    for j in range(tc):
        c_t = ty if tc == 1 else ty[:, j]
        c_v = vy if vc == 1 else vy[:, j]
        print(
            f"       col{j}: train mu={c_t.mean():+.4f} sd={c_t.std():.4f} "
            f"finite={np.isfinite(c_t).mean():.6f} | val mu={c_v.mean():+.4f} sd={c_v.std():.4f}"
        )
    if tc == 2:
        f = np.isfinite(ty[:, 0]) & np.isfinite(ty[:, 1])
        # If the two conditions were nearly identical there would be nothing for a
        # two-output model to learn that a one-output model does not already give.
        print(f"       r(col0,col1) train = {np.corrcoef(ty[f, 0], ty[f, 1])[0, 1]:.4f}")
    print(f"       train/val sequence overlap: {len(set(tr_s) & set(va_s)):,}")

# The eval panel is K562-only (1-D oracle arrays), so a two-column prediction has to pick a
# column. Prove the panel really is 1-D rather than assuming it.
from scaling_hp_search import load_all_test_sets  # noqa: E402

tests = load_all_test_sets()
nd = {k: np.asarray(v[1]).ndim for k, v in tests.items()}
print(f"\neval panel: {len(tests)} sets, oracle ndim set = {sorted(set(nd.values()))}")
if set(nd.values()) != {1}:
    print("  WARNING the panel is not uniformly 1-D:", {k: v for k, v in nd.items() if v != 1})
print("ALL OK" if ok else "SOME POOLS FAILED")
raise SystemExit(0 if ok else 1)
