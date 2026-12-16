"""A scaling ladder per strategy, which is how informativeness was proposed to be measured.

The question asks for a curve, not a point: start from the genomic training set, add
increasing numbers of sequences from one strategy, and compare the SLOPE across eval sets. We
have never measured a slope -- every corpus comparison so far is a single point at one
budget, which cannot distinguish a strategy that is better everywhere from one that is merely
ahead at the size we happened to pick.

Three steps per strategy give a slope; two replicates give it an error bar. Every rung is a
PREFIX of the same selection, so a larger rung strictly contains the smaller and the curve
varies only in how much was added -- the subsampling hazard the question raises (you cannot
randomly subsample a corpus an uncertainty rule would have ordered differently) is avoided by
never subsampling: each rung is what the rule itself would have chosen at that budget.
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
# The two best compositions and the equal mix, so the slopes being compared are ones we might
# actually order rather than arbitrary corpora.
MIX = [
    ("motif_shared_core", "motif_shared_core", ""),
    ("random", "random", ""),
    ("as10m", ALL6, AS10M),
]
STEPS = (37500, 75000, 150000)

rows = []
for name, src, w in MIX:
    for step in STEPS:
        for rep in (1, 2):
            rows.append(
                dict(
                    tag=f"sl-{name}_step{step}_rep{rep}",
                    sources=src,
                    weights=w,
                    size=300_000,
                    rule="epistemic",
                    rep=rep,
                    extra="",
                    step=step,
                )
            )

out = sys.argv[1]
cols = ["tag", "sources", "weights", "size", "rule", "rep", "extra"]
with open(out, "w") as fh:
    for r in rows:
        fh.write("\t".join(str(r[c]) or "-" for c in cols) + "\n")
# One line per rung so the runner can set PM_STEP per cell.
with open(out.replace(".tsv", "_steps.tsv"), "w") as fh:
    for r in rows:
        fh.write(f"{r['step']}\n")
pools = sorted({(r["sources"], r["weights"], r["size"], r["rep"]) for r in rows})
with open(out.replace(".tsv", "_pools.tsv"), "w") as fh:
    for s_, w_, sz, rep in pools:
        fh.write(f"{s_}\t{w_ or '-'}\t{sz}\t{rep}\n")
print(f"{len(rows)} cells (array 0-{len(rows) - 1}), {len(pools)} pools (array 0-{len(pools) - 1})")
