"""The experiment as it would actually be run: a trained base, then one acquisition round.

Everything so far has compared corpora built from a 30k or 300k seed with a small step. The
real run starts from the full genomic training set and buys ~100k more, so this mirrors that:
a 300k genomic base plus 100k acquired, which lands at 400k and gives the second budget point
the learning-curve analysis needs (300k base alone is the first).

The design follows the protocol from the stats discussion:

  THE REPLICATE IS A RUN. Each rep index is an independently generated pool AND an
  independent selection, not a reseeded training run on one acquired set.
  THE DESIGN IS PAIRED. Every strategy appears at every rep index, so rep is a block and
  MCB operates on within-block differences, which removes the pool term -- the largest one.
  THE ENDPOINT IS FIXED IN ADVANCE: OOD Pearson at 400k, with genomic and random_32k
  reported but not used to choose.

Strategies are the three compositions MCB could not separate (motif_shared_core, as10m,
random) plus union6 as a control that MCB placed outside the best set, crossed with the two
acquisition rules that survived the rule-level MCB.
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
EQUAL = ",".join(["16.67"] * 6)

COMPS = [
    ("motif_shared_core", "motif_shared_core", ""),
    ("as10m", ALL6, AS10M),
    ("random", "random", ""),
    ("union6", ALL6, EQUAL),
]
RULES = ["epistemic", "expected_activity"]
REPS = (1, 2, 3)

rows = []
for cname, src, w in COMPS:
    for rule in RULES:
        for rep in REPS:
            rows.append(
                (f"{cname}_300000_{rule}_rep{rep}", src, w or "-", "300000", rule, str(rep), "-")
            )

out = sys.argv[1]
with open(out, "w") as fh:
    for r in rows:
        fh.write("\t".join(r) + "\n")
# Every cell buys the same 100k, so the only thing varying is which sequences.
with open(out.replace(".tsv", "_steps.tsv"), "w") as fh:
    for _ in rows:
        fh.write("100000\n")
pools = sorted({(r[1], r[2], r[3], r[5]) for r in rows})
with open(out.replace(".tsv", "_pools.tsv"), "w") as fh:
    for s_, w_, sz, rep in pools:
        fh.write(f"{s_}\t{w_}\t{sz}\t{rep}\n")
print(
    f"{len(rows)} cells (array 0-{len(rows) - 1}), {len(pools)} pools "
    f"(array 0-{len(pools) - 1}); every cell is 300k base + 100k acquired = 400k"
)
