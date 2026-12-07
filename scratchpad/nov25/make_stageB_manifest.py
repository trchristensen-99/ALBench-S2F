"""Write the Stage B cell list as a manifest, one row per array task.

Stage A was a clean product of two lists, so index arithmetic expressed it. Stage B is not:
it crosses leave-one-out compositions, weighted mixtures, four acquisition rules and three
independent pool replicates, and each part has a different shape. Encoding that as nested
divmod on SLURM_ARRAY_TASK_ID would be unreadable and, worse, unverifiable -- the way to find
out which cell ran would be to re-derive the arithmetic by hand.

So the design is written out once, here, and the job script just reads line N. The manifest is
also the record of what the grid WAS, which matters because these cells are compared against
Stage A's and a silently different design would read as a result.

Four blocks:

  B1 leave-one-out   each 5-way mixture, so the marginal contribution of a reservoir can be
                     read IN a mixture rather than alone. Stage A gave the singletons; a
                     mixture deliverable needs the margin, because the best single reservoir
                     is not necessarily the one worth adding to what you already have.
  B2 proportions     the same six reservoirs at different shares. "Which reservoirs" and "in
                     what proportion" are different questions and only the first was asked.
  B3 rules           the acquisition axis, affordable now that farthest-point runs on the GPU.
                     BADGE ships with its two controls wherever it appears, because a BADGE
                     that has silently degenerated to k-means++ on zero vectors returns a
                     full, plausible batch with nothing in the output to say so.
  B4 replicates      Stage A on independently generated pools. Its OOD numbers rest on one
                     pool and a 2-seed spread whose sd is ~8x every other endpoint, so the
                     close calls there are not yet separable.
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
SIZES = (100_000, 300_000, 1_000_000)
GENOMIC = {"zoonomia_orthologs", "evoaug_paper2023", "mutagenesis"}

rows: list[dict] = []


def add(tag, sources, size, rule, rep=1, weights="", extra=""):
    rows.append(
        dict(tag=tag, sources=sources, weights=weights, size=size, rule=rule, rep=rep, extra=extra)
    )


# B1: leave-one-out, all three sizes -- the size slope of a margin is itself informative,
# since Stage A showed weak compositions gain from depth and strong ones do not.
for drop in SIX:
    keep = ",".join(s for s in SIX if s != drop)
    for sz in SIZES:
        add(f"lo-{drop}_{sz}_epistemic", keep, sz, "epistemic")

# B2: proportions. Equal six-way is Stage A's union6, so it is not repeated here.
PROP = {
    # Named for what they tilt towards; weights are in SIX order.
    "genomic3x": [1, 1, 1, 3, 3, 3],
    "motif3x": [1, 3, 3, 1, 1, 1],
    "random6x": [6, 1, 1, 1, 1, 1],
    # The mixture the 10M rung's own rule converged on, from the ps119 audit.
    "as10m": [45.7, 29.0, 13.3, 3.9, 3.8, 4.2],
}
for name, w in PROP.items():
    for sz in SIZES:
        add(f"prop-{name}_{sz}_epistemic", ALL6, sz, "epistemic", weights=",".join(map(str, w)))

# B3: rules. main.2 is the diversity rule's best embedding layer (ly93: OOD 0.8508 there vs
# 0.8213 at head.2), so that is the layer it is given rather than the one we had been using.
RULES = [
    ("diversity_kmeans", "--embed-layer main.2"),
    ("unc_then_diverse", "--oversample 4"),
    ("badge", ""),
    ("badge_epistemic_only", ""),
    ("badge_kmeanspp_only", ""),
    # Epistemic selected a label mean of 2.38 against a pool mean of 1.21, so part of its
    # gain may be that it is picking active sequences rather than ambiguous ones. This
    # scores uncertainty ABOVE the trend at each activity level; if it matches random,
    # epistemic's advantage was an activity effect all along.
    ("activity_normalized", ""),
]
for rule, extra in RULES:
    for sz in SIZES:
        add(f"union6_{sz}_{rule}", ALL6, sz, rule, extra=extra)
    for nm in ("motif_shared_core", "random"):
        add(f"{nm}_300000_{rule}", nm, 300_000, rule, extra=extra)

# B4: Stage A's seven compositions at 300k on two further independently generated pools.
for rep in (2, 3):
    for nm in SIX + ["union6"]:
        src = ALL6 if nm == "union6" else nm
        add(f"{nm}_300000_epistemic_rep{rep}", src, 300_000, "epistemic", rep=rep)


def main() -> int:
    out = sys.argv[1] if len(sys.argv) > 1 else "stageB_manifest.tsv"
    # Check the rule names against the registry here, not in 69 jobs that each discover the
    # typo three seconds in. An earlier arm lost all six of its cells that way.
    from albench.acquisition.run_al import METHODS

    bad = sorted({r["rule"] for r in rows} - set(METHODS))
    if bad:
        raise SystemExit(f"unknown acquisition rule(s) {bad}; have {sorted(METHODS)}")
    seen = set()
    for r in rows:
        key = (r["tag"], r["rep"])
        if key in seen:
            raise SystemExit(f"duplicate cell in the manifest: {key}")
        seen.add(key)
    # "-" rather than an empty field. Tab counts as IFS *whitespace* in the shell, so a run of
    # tabs collapses to one delimiter and an empty column silently shifts every later column
    # left -- which is how `rep` came back empty and the builds asked for "big10M_rep.npz".
    cols = ["tag", "sources", "weights", "size", "rule", "rep", "extra"]
    with open(out, "w") as fh:
        for r in rows:
            fh.write("\t".join(str(r[c]) or "-" for c in cols) + "\n")
    print(f"{len(rows)} cells -> {out}")

    # The distinct pools the cells need. Several rules share one pool -- the whole rule block
    # runs on the same six-way mixture -- so building per cell would do the same multi-gigabyte
    # work five times over, and concurrently, which is also how two cells race on one file.
    pools = sorted({(r["sources"], r["weights"], r["size"], r["rep"]) for r in rows})
    pout = out.replace(".tsv", "_pools.tsv")
    with open(pout, "w") as fh:
        for s, w, sz, rep in pools:
            fh.write(f"{s}\t{w or '-'}\t{sz}\t{rep}\n")
    print(f"{len(pools)} distinct pools -> {pout}  (array spec: 0-{len(pools) - 1})")
    for blk, n in (
        ("B1 leave-one-out", sum(t["tag"].startswith("lo-") for t in rows)),
        ("B2 proportions", sum(t["tag"].startswith("prop-") for t in rows)),
        ("B3 rules", sum(any(t["tag"].endswith(r) for r, _ in RULES) for t in rows)),
        ("B4 replicates", sum("_rep" in t["tag"] for t in rows)),
    ):
        print(f"  {blk:<20} {n:>3}")
    print(f"array spec: 0-{len(rows) - 1}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
