"""Which oracle wrote the labels the 600k cells would train on?

The labelling run reports its fresh oracle_v3 K562 ensemble agreeing with the stored
oracle_labels of chr_train_all_alleles.npz at r=0.971, max|diff| 5.96. That is far from the
r=1.000 a re-computation of the same quantity would give, so the stored column is a different
vintage -- and the file predates the oracle_v3 checkpoints by four months. This matters
because every cell at 10k-300k trained on grid_pools pools that ARE stamped oracle_v3: if the
600k corpus carries older labels, a 600k result is not on the same target as the archive it
will be compared with.

The test is a join on sequence: for rows that appear in both the oracle_v3-stamped
genomic_d300000 pool and the 600k corpus, do the two files give the same label?
"""

from __future__ import annotations

import numpy as np

REPO = "/grid/wsbs/home_norepl/christen/ALBench-S2F"
BIG = f"{REPO}/outputs/chr_split_cache/chr_train_all_alleles.npz"
STAMPED = f"{REPO}/outputs/grid_pools/k562_nested/genomic_d300000.npz"
FRESH = "/grid/koo/home/christen/nov25_extra/pools_multicell/ar190_600k/shard0.multicell.npz"


def rpear(a, b):
    f = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[f], b[f])[0, 1]), float(np.abs(a[f] - b[f]).mean()), int(f.sum())


big = np.load(BIG, allow_pickle=True)
big_seq = [str(s) for s in big["sequences"]]
big_lab = np.asarray(big["oracle_labels"], np.float64)
idx = {s: i for i, s in enumerate(big_seq)}
print(f"600k corpus: {len(big_seq):,} rows, keys {sorted(big.files)}")

st = np.load(STAMPED, allow_pickle=True)
print(
    f"stamped pool: {len(st['sequences']):,} rows, oracle_id="
    f"{str(st['oracle_id']) if 'oracle_id' in st.files else 'UNSTAMPED'}"
)
st_seq = [str(s) for s in st["sequences"]]
st_lab = np.asarray(st["oracle_labels"], np.float64)
hit = [(i, idx[s]) for i, s in enumerate(st_seq) if s in idx]
print(f"sequences shared with the 600k corpus: {len(hit):,}")
if hit:
    a = st_lab[[i for i, _ in hit]]
    b = big_lab[[j for _, j in hit]]
    r, mad, n = rpear(a, b)
    print(
        f"  stamped oracle_v3 label vs the 600k corpus's stored label: "
        f"r={r:.6f} mean|diff|={mad:.4f} n={n:,}"
    )

fr = np.load(FRESH, allow_pickle=True)
fr_seq = [str(s) for s in fr["sequences"]]
for col in ("k562_label", "k562_ens"):
    if col in fr.files:
        v = np.asarray(fr[col], np.float64)
        b = big_lab[[idx[s] for s in fr_seq]]
        r, mad, n = rpear(v, b)
        print(
            f"  fresh {col} (oracle_v3 ensemble) vs stored label: r={r:.6f} "
            f"mean|diff|={mad:.4f} n={n:,}"
        )
hitf = [(i, idx[s]) for i, s in enumerate(st_seq) if s in idx]
fr_idx = {s: i for i, s in enumerate(fr_seq)}
both = [(fr_idx[s], i) for i, s in enumerate(st_seq) if s in fr_idx]
print(f"sequences shared between the stamped pool and shard0: {len(both):,}")
if both:
    a = np.asarray(fr["k562_label"], np.float64)[[i for i, _ in both]]
    b = st_lab[[j for _, j in both]]
    r, mad, n = rpear(a, b)
    print(
        f"  fresh oracle_v3 ensemble vs the stamped pool's label: r={r:.6f} "
        f"mean|diff|={mad:.4f} n={n:,}"
    )
