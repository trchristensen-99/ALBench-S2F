"""w330: is the 1M human two-condition pool an extension of a smaller one, or a different
corpus? A size contrast is only a size contrast if the rows at the smaller D are the same
rows. The motif pools carry `extended_from` and `n_base`, which is a claim; this checks it.
"""

from __future__ import annotations

import hashlib

import numpy as np

PM = "/grid/koo/home/christen/nov25_extra/pools_multicell"


def h(s) -> int:
    b = s if isinstance(s, bytes) else str(s).encode()
    return int.from_bytes(hashlib.blake2b(b, digest_size=8).digest(), "little")


def hashes(seqs) -> np.ndarray:
    return np.array([h(s) for s in seqs], dtype=np.uint64)


def main() -> None:
    files = [
        "motif_shared_core_d1000000.multicell.npz",
        "motif_ct_enriched_d1000000.multicell.npz",
        "genomic_d300000.multicell.npz",
        "random_d300000.multicell.npz",
        "mutagenesis_d300000.multicell.npz",
    ]
    data = {}
    for f in files:
        z = np.load(f"{PM}/{f}", allow_pickle=True)
        seqs = z["sequences"]
        k562 = np.asarray(z["oracle_labels"], float)
        hep = np.asarray(z["hepg2_label"], float)
        meta = {
            k: (z[k].item() if z[k].shape == () else z[k])
            for k in ("strategy", "extended_from", "n_base", "oracle_id", "provenance")
            if k in z.files
        }
        hs = hashes(seqs)
        u = np.unique(hs).size
        data[f] = hs
        print(f"--- {f}")
        print(f"    n={len(seqs)}  unique seqs={u}  duplicates={len(seqs) - u}")
        print(
            f"    K562 (oracle_labels): mean={k562.mean():+.4f} sd={k562.std():.4f} "
            f"finite={np.isfinite(k562).mean():.4f}"
        )
        print(
            f"    HepG2 (hepg2_label) : mean={hep.mean():+.4f} sd={hep.std():.4f} "
            f"finite={np.isfinite(hep).mean():.4f}"
        )
        print(
            f"    r(K562,HepG2)={np.corrcoef(k562, hep)[0, 1]:.4f}  var(diff)={np.var(k562 - hep):.4f}"
        )
        for k, v in meta.items():
            s = str(v)
            print(f"    {k}: {s[:200]}")
        if "hepg2_source" in z.files:
            src = z["hepg2_source"]
            vals, cnt = np.unique(src, return_counts=True)
            print(f"    hepg2_source: {dict(zip([str(v) for v in vals], cnt.tolist()))}")
        print()

    base = "motif_shared_core_d1000000.multicell.npz"
    for f in files:
        if f == base:
            continue
        n = min(len(data[f]), len(data[base]))
        pref = int((data[f][:n] == data[base][:n]).sum())
        ov = np.intersect1d(np.unique(data[f]), np.unique(data[base])).size
        print(
            f"  {f} vs {base}: first {n:,} rows identical in order = {pref:,}; set overlap = {ov:,}"
        )

    # Is the 1M pool a nested extension of its own first 300k? (i.e. can D vary alone)
    print()
    print("  a size ladder inside the 1M pool is free: rows 0..D are a prefix by construction;")
    print("  what matters is that the label distribution does not drift along the pool.")
    for f in (base, "motif_ct_enriched_d1000000.multicell.npz"):
        z = np.load(f"{PM}/{f}", allow_pickle=True)
        y = np.asarray(z["oracle_labels"], float)
        hp = np.asarray(z["hepg2_label"], float)
        for lo, hi in ((0, 100_000), (100_000, 300_000), (300_000, 600_000), (600_000, 1_000_000)):
            print(
                f"    {f[:24]:24s} rows {lo:>7,}-{hi:<9,} K562 mean={y[lo:hi].mean():+.4f} "
                f"sd={y[lo:hi].std():.4f} | HepG2 mean={hp[lo:hi].mean():+.4f} sd={hp[lo:hi].std():.4f}"
            )
        print()


if __name__ == "__main__":
    main()
