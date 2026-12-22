"""Enumerate the +100k reservoir x acquisition grid as one manifest per pipeline stage.

WHY a manifest instead of a loop per stage: the stages run as separate Slurm arrays hours
apart, and the only way they agree on what a cell IS -- which pool, which rule, which
replicate draw, which output path -- is to derive every stage's task list from the same
table. Three naming conventions have already cost this project a dead-looking run.

A replicate here is a whole draw: an independently built candidate pool AND an independent
selection from it, never a reseed of the trainer. Pool-to-pool sd on the cell-type-specific
designed set is about 0.020 against 0.0105 for seeds, so reseeding would understate the
uncertainty by half and the MCB best-set would come out far too small.

The al160 cells already exist on disk, selected and labelled on Dec 17; this regenerates
their paths so the same table drives their training without re-running selection.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

POOLS = "/grid/koo/home/christen/nov25_extra/pools"
RX = "/grid/koo/home/christen/nov25_extra/rx190"
REPO = "/grid/wsbs/home_norepl/christen/ALBench-S2F"
BANK = "/grid/koo/home/christen/nov25_extra/outputs/pm124/bank30k/bench38_ln_e500_wd2_30k_c20_pm124_seed30000"

# The md5-prefixed names build_mix_pool.py gives its artefacts. These are not guessed: they
# are the `acq_from` stamps read back off the al160 selections, so the new rules select from
# exactly the pools the existing epistemic arms selected from. Spelling them out beats
# recomputing the hash -- a missing one then fails on a path that can be checked by eye
# rather than silently addressing a pool nobody built.
MIX = {
    "random": "pm125_61ecbc41_equal_300000_s300000_rep{rep}.npz",
    "motif_shared_core": "pm125_83b232bb_equal_300000_s300000_rep{rep}.npz",
    "as10m": "pm125_73c9afcf_45.7-29.0-13.3-3.9-3.8-4.2_300000_s300000_rep{rep}.npz",
    "union6": "pm125_73c9afcf_16.67-16.67-16.67-16.67-16.67-16.67_300000_s300000_rep{rep}.npz",
}
# genomic has no mixture pool; its independent 300k draws live with the other replicate pools
# and are already oracle-labelled, so a selection from them needs no labelling pass.
GENOMIC = REPO + "/outputs/grid_pools/k562_reps/genomic_r{rep}_d300000.npz"

RESERVOIRS = ("random", "motif_shared_core", "as10m", "union6", "genomic")
RULES = ("random", "epistemic")
REPS = (1, 2, 3)
N_ADD = 100_000


def al160_sel(res: str, rule: str, rep: int) -> str:
    return f"{POOLS}/lab_al160_{res}_300000_{rule}_rep{rep}_n100000.npz"


def cells():
    """Yield one dict per (reservoir, rule, replicate) cell with every path it needs."""
    for res in RESERVOIRS:
        for rule in RULES:
            for rep in REPS:
                tag = f"{res}_{rule}_rep{rep}"
                if res == "genomic":
                    pool, seed_size, labelled = GENOMIC.format(rep=rep), 0, True
                else:
                    pool, seed_size, labelled = (
                        f"{POOLS}/{MIX[res].format(rep=rep)}",
                        300_000,
                        False,
                    )
                existing = al160_sel(res, rule, rep)
                yield {
                    "tag": tag,
                    "reservoir": res,
                    "rule": rule,
                    "rep": rep,
                    "pool": pool,
                    "seed_size": seed_size,
                    "pool_prelabelled": labelled,
                    # al160 ran the epistemic rule on the four mixture reservoirs and labelled
                    # the result; reuse it rather than spending the oracle twice.
                    "reuse": existing if (rule == "epistemic" and res != "genomic") else "",
                    "sel": f"{RX}/sel/sel_rx190_{tag}_n{N_ADD}.npz",
                    "lab": f"{RX}/sel/lab_rx190_{tag}_n{N_ADD}.npz",
                    "data": f"{RX}/data/rx190_{tag}.npz",
                    "out_dir": f"{RX}/models/{tag}",
                }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="/grid/koo/home/christen/nov25_extra/bin")
    ap.add_argument("--check", action="store_true", help="fail if an input pool is missing")
    a = ap.parse_args()

    rows = list(cells())
    if a.check:
        missing = [c["pool"] for c in rows if not os.path.exists(c["pool"])]
        missing += [c["reuse"] for c in rows if c["reuse"] and not os.path.exists(c["reuse"])]
        if missing:
            raise SystemExit("missing inputs:\n  " + "\n  ".join(sorted(set(missing))))

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Stage 1: only the cells whose selection does not already exist from al160.
    sel = [c for c in rows if not c["reuse"]]
    with open(out / "rx190_select.tsv", "w") as f:
        for c in sel:
            f.write(
                f"{c['tag']}\t{c['pool']}\t{c['seed_size']}\t{c['rule']}\t{c['rep']}\t{c['sel']}\n"
            )

    # Stage 2: label only the selections whose candidate pool carried no labels.
    lab = [c for c in sel if not c["pool_prelabelled"]]
    with open(out / "rx190_label.tsv", "w") as f:
        for c in lab:
            f.write(f"{c['tag']}\t{c['sel']}\t{c['lab']}\n")

    # Stage 3/4: every cell, pointing at whichever labelled selection it ends up with.
    with open(out / "rx190_build.tsv", "w") as f:
        for c in rows:
            src = c["reuse"] or (c["lab"] if not c["pool_prelabelled"] else c["sel"])
            f.write(f"{c['tag']}\t{src}\t{c['data']}\t{c['reservoir']}\t{c['rule']}\t{c['rep']}\n")
    base_data = "/grid/koo/home/christen/nov25_extra/outputs/mc180/mc180_data.npz"
    with open(out / "rx190_train.tsv", "w") as f:
        for c in rows:
            # One member per replicate: MCB averages members within a replicate first, so a
            # second member buys far less than a second replicate would.
            f.write(f"{c['tag']}\t{c['data']}\t{c['out_dir']}\t{190_000 + c['rep']}\n")
        # The 639k base, retrained here only because the six members trained on Dec 21
        # predate the evaluation panel and this script saves predictions, not weights, so
        # their panel columns cannot be recovered without a rerun. These three carry the
        # panel; the Dec 21 six remain the better estimate of the base on chr7/13.
        # They are NOT an MCB arm: seeds are not independent draws, and treating them as
        # replicates would halve the error bar the comparison is judged against.
        for rep in REPS:
            f.write(f"base_none_rep{rep}\t{base_data}\t{RX}/models/base_none\t{190_100 + rep}\n")

    print(f"cells {len(rows)} | select {len(sel)} | label {len(lab)} | train {len(rows) + 3}")
    for name in ("select", "label", "build", "train"):
        p = out / f"rx190_{name}.tsv"
        print(f"  {p}  ({sum(1 for _ in open(p))} tasks)")
    print("DONE_RX190_MANIFEST")


if __name__ == "__main__":
    main()
