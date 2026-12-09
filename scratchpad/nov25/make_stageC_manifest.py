"""Stage C: is active learning here actually an ACTIVITY effect?

Stage B's `activity_normalized` control scored 0.5369 OOD against random's 0.5636 and
epistemic's 0.6739. That control keeps the uncertainty signal but removes its correlation
with predicted activity -- and removing it does not merely erase epistemic's advantage, it
lands below random. The natural reading is that most of what epistemic buys is that uncertain
sequences are also active ones, and the study has been calling that "informativeness".

If that is right it reframes the deliverable: the recommendation would be "order active
sequences", which is far simpler, cheaper to compute, and says something quite different
about active learning than the current framing. It has to be settled before the registered
report fixes its hypotheses, so this is the first thing Stage C runs.

The decisive comparison is `expected_activity`, which ranks by predicted activity alone with
no uncertainty term at all:

    expected_activity ~ epistemic      -> the gain IS activity; say so and simplify
    expected_activity << epistemic     -> uncertainty contributes beyond activity
    expected_activity >> epistemic     -> we have been using the wrong rule entirely

Stage B's rule block also rested on a single pool while the between-pool sd on OOD (0.020) is
twice the between-seed sd (0.010), so no two adjacent rules there were separable. Every cell
here runs on all three independent pools.

Two mixtures, because the rule ranking need not be the same on both: the equal six-way mix
Stage A used throughout, and `as10m` -- the mixture a 10M pool's own uncertainty rule
converged on, which Stage B found to be the best of the four proportion variants on OOD.
"""

from __future__ import annotations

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

RULES = [
    # The comparison the stage exists for.
    ("expected_activity", ""),
    ("epistemic", ""),
    ("activity_normalized", ""),
    ("random", ""),
    # Stage B's best rule, carried forward so the ranking is on the same footing.
    ("badge_epistemic_only", ""),
    # The outline asks for activity-bin coverage and BatchBALD; both exist and neither has
    # been measured on these corpora. BatchBALD records n_informative_, and the runner holds
    # it to that -- an M-member posterior has rank <= M-1, so most of a large batch can be
    # arbitrary picks with nothing in the output to say so.
    ("coverage_epistemic", ""),
    ("batchbald", ""),
]
MIX = {"union6": "", "as10m": AS10M}

rows = []
for mixname, weights in MIX.items():
    for rule, extra in RULES:
        for rep in (1, 2, 3):
            rows.append(
                dict(
                    tag=f"{mixname}_300000_{rule}_rep{rep}",
                    sources=ALL6,
                    weights=weights,
                    size=300_000,
                    rule=rule,
                    rep=rep,
                    extra=extra,
                )
            )


def main() -> int:
    out = sys.argv[1] if len(sys.argv) > 1 else "stageC_manifest.tsv"
    from albench.acquisition.run_al import METHODS

    bad = sorted({r["rule"] for r in rows} - set(METHODS))
    if bad:
        raise SystemExit(f"unknown acquisition rule(s) {bad}; have {sorted(METHODS)}")
    if len({(r["tag"], r["rep"]) for r in rows}) != len(rows):
        raise SystemExit("duplicate cell in the manifest")

    cols = ["tag", "sources", "weights", "size", "rule", "rep", "extra"]
    with open(out, "w") as fh:
        for r in rows:
            fh.write("\t".join(str(r[c]) or "-" for c in cols) + "\n")
    pools = sorted({(r["sources"], r["weights"], r["size"], r["rep"]) for r in rows})
    pout = out.replace(".tsv", "_pools.tsv")
    with open(pout, "w") as fh:
        for s, w, sz, rep in pools:
            fh.write(f"{s}\t{w or '-'}\t{sz}\t{rep}\n")
    print(f"{len(rows)} cells -> {out}   (array 0-{len(rows) - 1})")
    print(f"{len(pools)} distinct pools -> {pout}   (array 0-{len(pools) - 1})")
    print(f"rules: {[r for r, _ in RULES]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
