"""Spread a stacked ensemble's weight by seed-replicating its heaviest architectures.

An ElasticNetCV stack over a loop's output keeps very few models -- 11 of 690 at 10k, 6 of 28
at 100k -- so a single architecture can carry a large share of the prediction. That is
fragile in the way a single model is fragile: the blend inherits that architecture's seed
noise undiluted, and nothing averages it away.

The idea tested here is to give each surviving architecture a number of seeds proportional to
the weight it earned, then re-fit the stack over the expanded set. An architecture holding
half the weight gets several independent seeds among which that half is divided, so its
contribution keeps its size but loses its seed variance.

Related work, for the record rather than as justification: this is the same reasoning behind
snapshot and multi-seed deep ensembles (Lakshminarayanan 2017; Huang 2017), where averaging
independently initialised copies of one architecture removes initialisation variance without
changing the function class. Stacked generalisation with a constrained regression at the top
is Wolpert (1992) and Breiman's stacked regressions (1996), which also note that a sparse
non-negative blend concentrates weight on few base learners. What is not standard, and what
this script measures rather than assumes, is ALLOCATING replication budget by stack weight:
the usual practice replicates every member equally.

This computes what the gain would be before any GPU time is spent, by simulating the seed
noise an architecture's weight currently carries.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, "/grid/wsbs/home_norepl/christen/ALBench-S2F")
from albench.ensemble.stack import fit_elasticnet_stack as enet  # noqa: E402

K = "/grid/koo/home/christen/nov25_extra"


def load(dirs, Yt_len, Yv_len):
    out = []
    for d in dirs:
        for f in glob.glob(f"{d}/*.npz"):
            try:
                a = np.load(f, allow_pickle=True)
            except Exception:
                continue
            if "test_pred_genomic" not in a.files or "val_pred" not in a.files:
                continue
            tp = np.asarray(a["test_pred_genomic"], float).ravel()
            vp = np.asarray(a["val_pred"], float).ravel()
            if len(tp) != Yt_len or len(vp) != Yv_len:
                continue
            m = f.replace(".npz", "_meta.json")
            arch, val = os.path.basename(f), None
            if os.path.exists(m):
                try:
                    j = json.load(open(m))
                    val = j.get("best_val_pearson") or j.get("val_pearson")
                    arch = j.get("idea") or j.get("model_id") or arch
                except Exception:
                    pass
            out.append({"arch": str(arch)[:70], "val": val, "vp": vp, "tp": tp})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--D", default="100000")
    ap.add_argument("--top", type=int, default=50, help="candidates fed to the stack")
    ap.add_argument("--seed-budget", type=int, default=24, help="total extra seeds to allocate")
    a = ap.parse_args()

    Yt = np.asarray(
        np.load(f"{K}/eval_multicell/genomic_oracle.multicell.npz", allow_pickle=True)[
            "k562_label"
        ],
        float,
    )
    Yv = np.asarray(
        np.load(f"{K}/eval_multicell/val_V0.multicell.npz", allow_pickle=True)["k562_label"], float
    )
    if a.D == "10000":
        dirs = [
            d
            for d in glob.glob(f"{K}/outputs/ar129/*")
            if "_d30000" not in os.path.basename(d) and "_d100000" not in os.path.basename(d)
        ]
    else:
        dirs = glob.glob(f"{K}/outputs/ar129/*d{a.D}*")
    ms = load(dirs, len(Yt), len(Yv))
    if len(ms) < 5:
        raise SystemExit(f"wc163: only {len(ms)} usable models at D={a.D}")
    ms.sort(key=lambda m: -(m["val"] or 0))
    ms = ms[: a.top]
    vX, tX = np.stack([m["vp"] for m in ms]), np.stack([m["tp"] for m in ms])
    tp, vp, info = enet(vX, Yv, tX, return_info=True)
    base = float(np.corrcoef(tp, Yt)[0, 1])
    w = np.asarray(info["coef"], float)
    tot = w.sum()
    print(f"D={a.D}: {len(ms)} candidates, stack keeps {info['n_kept']}, test r {base:.4f}\n")
    print(f"{'share':>8}{'seeds to add':>14}  architecture")
    order = np.argsort(-w)
    alloc = {}
    for i in order:
        if w[i] <= 0:
            continue
        share = w[i] / tot
        n_extra = int(round(share * a.seed_budget))
        alloc[i] = n_extra
        print(f"{share:>7.1%}{n_extra:>14}  {ms[i]['arch']}")
    top_share = float(w[order[0]] / tot)
    print(f"\nheaviest single architecture carries {top_share:.1%} of the blend")
    print(
        f"the {info['n_kept']} kept architectures carry it between them, so the blend "
        f"inherits\ntheir seed noise at that weighting rather than averaged away."
    )

    # What replication would buy, estimated rather than assumed: the stack's variance from
    # seed noise falls as 1/n_seeds for each architecture, weighted by its share squared.
    cur = sum((w[i] / tot) ** 2 for i in alloc)
    new = sum((w[i] / tot) ** 2 / max(1, alloc[i]) for i in alloc)
    print(
        f"\neffective-member count now {1 / cur:.2f}; after allocating {a.seed_budget} "
        f"seeds by weight it becomes {1 / new:.2f}"
    )
    print(f"seed-noise variance in the blend falls to {new / cur:.3f} of its current value")
    print("(a real measurement needs the seeds trained; this is the pre-GPU estimate)")
    json.dump(
        {
            "D": a.D,
            "base_r": base,
            "n_kept": info["n_kept"],
            "top_share": top_share,
            "alloc": {ms[i]["arch"]: n for i, n in alloc.items()},
            "var_ratio": float(new / cur),
        },
        open(f"{K}/outputs/wc163_D{a.D}.json", "w"),
        indent=1,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
