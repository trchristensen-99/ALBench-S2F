"""A composition grid at the main run's scale.

The eval panel collapses at 300k: across the 35 arms we have there, every endpoint agrees
with every other (the greedy uncorrelated set is one useful endpoint, against four at 60k).
But those arms vary only in pool size and acquisition size. Whether the panel can separate
corpora that differ in COMPOSITION at this scale is untested -- and composition is what the
main run varies, so the panel it will be read with has never been checked on the kind of
difference it has to detect.

This is also the composition finding's first replicate at the scale it will be used.
"""

import sys

SIX = [
    "random",
    "motif_shared_core",
    "motif_ct_enriched",
    "evoaug_paper2023",
    "mutagenesis",
    "zoonomia_orthologs",
]
ALL6 = ",".join(SIX)
AS10M = "45.7,29.0,13.3,3.9,3.8,4.2"
MIX = [(n, n, "") for n in SIX] + [("union6", ALL6, ""), ("as10m", ALL6, AS10M)]

rows = []
for name, src, w in MIX:
    for rep in (1, 2, 3):
        rows.append(
            dict(
                tag=f"{name}_300000_epistemic_rep{rep}",
                sources=src,
                weights=w,
                size=300_000,
                rule="epistemic",
                rep=rep,
                extra="",
            )
        )

out = sys.argv[1]
cols = ["tag", "sources", "weights", "size", "rule", "rep", "extra"]
with open(out, "w") as fh:
    for r in rows:
        fh.write("\t".join(str(r[c]) or "-" for c in cols) + "\n")
pools = sorted({(r["sources"], r["weights"], r["size"], r["rep"]) for r in rows})
with open(out.replace(".tsv", "_pools.tsv"), "w") as fh:
    for s_, w_, sz, rep in pools:
        fh.write(f"{s_}\t{w_ or '-'}\t{sz}\t{rep}\n")
print(f"{len(rows)} cells (array 0-{len(rows) - 1}), {len(pools)} pools (array 0-{len(pools) - 1})")
