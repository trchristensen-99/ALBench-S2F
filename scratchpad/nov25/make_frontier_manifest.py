"""The trade-off frontier between the two objectives that actually conflict.

Scoring every corpus under the real effect endpoints collapses the objective profiles into
two clusters. Variant-effect deltas, perturbation levels and genomic generalisation agree with
each other at Spearman 0.86-0.96 and are best served by `evoaug_paper2023`. Design on
high-activity sequences is uncorrelated or slightly anti-correlated with all three
(-0.07, 0.00, -0.14) and is best served by `motif_shared_core`. Sequence-space exploration
sits between them.

So the library does not need five allocations, and there is no single best corpus. There is
one ratio: how much of the order goes to perturbation-like sequence and how much to
motif-like sequence. This walks that ratio and measures both objectives at every point, which
is the Pareto frontier the allocation decision is actually made on -- and it answers a
question no ranking can, namely what a mixed corpus costs each objective relative to the
corpus that objective would have chosen alone.

The poles are the cluster-optimal corpora rather than arbitrary endpoints, and the
perturbation pole splits its share equally between the two perturbation reservoirs, which
scored 1.07 and 0.83 on the genomic profile and 0.53 and 0.45 on perturbation levels -- close
enough that preferring one would be reading noise.

Three independent pools at every rung: the between-pool sd on OOD is ~0.020, twice the
between-seed sd, and the interesting part of a frontier is usually its middle, where the
rungs are closest together.
"""

from __future__ import annotations

import sys

# Order matters: weights below are written in this order.
SRC = "evoaug_paper2023,mutagenesis,motif_shared_core"
# Share of the pool given to the DESIGN pole at each rung.
DESIGN_SHARE = (0.0, 0.17, 0.33, 0.5, 0.67, 0.83, 1.0)
RULE = "epistemic"

rows = []
for p in DESIGN_SHARE:
    w = [(1 - p) / 2, (1 - p) / 2, p]
    # A zero share would leave a reservoir in the stamped composition while contributing
    # nothing, so the pole rungs name only the reservoirs they actually contain.
    if p == 0.0:
        src, wt = "evoaug_paper2023,mutagenesis", "0.5,0.5"
    elif p == 1.0:
        src, wt = "motif_shared_core", "1"
    else:
        src, wt = SRC, ",".join(f"{x:.4f}" for x in w)
    for rep in (1, 2, 3):
        rows.append(
            dict(
                tag=f"frontier-d{int(round(p * 100)):03d}_300000_{RULE}_rep{rep}",
                sources=src,
                weights=wt,
                size=300_000,
                rule=RULE,
                rep=rep,
                extra="",
            )
        )


def main() -> int:
    out = sys.argv[1] if len(sys.argv) > 1 else "frontier_manifest.tsv"
    from albench.acquisition.run_al import METHODS

    bad = sorted({r["rule"] for r in rows} - set(METHODS))
    if bad:
        raise SystemExit(f"unknown acquisition rule(s) {bad}")
    if len({r["tag"] for r in rows}) != len(rows):
        raise SystemExit("duplicate cell in the manifest")

    cols = ["tag", "sources", "weights", "size", "rule", "rep", "extra"]
    with open(out, "w") as fh:
        for r in rows:
            fh.write("\t".join(str(r[c]) or "-" for c in cols) + "\n")
    pools = sorted({(r["sources"], r["weights"], r["size"], r["rep"]) for r in rows})
    with open(out.replace(".tsv", "_pools.tsv"), "w") as fh:
        for s, w, sz, rep in pools:
            fh.write(f"{s}\t{w or '-'}\t{sz}\t{rep}\n")
    print(f"{len(rows)} cells -> {out}   (array 0-{len(rows) - 1})")
    print(f"{len(pools)} pools -> {out.replace('.tsv', '_pools.tsv')}   (array 0-{len(pools) - 1})")
    print(f"design share rungs: {DESIGN_SHARE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
