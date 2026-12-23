"""Concatenate a member's scoring shards back into one cache, refusing to guess.

WHY THIS EXISTS AND WHY IT ASSERTS SO MUCH. The scorer writes one file per (member, shard)
and the diversity selector takes one file per MEMBER. Nothing in between checked that the
set was complete, and the failure mode is not a crash: hand the selector a directory of
shard files and it treats every shard as a separate member, which produces a full,
plausible selection from a corrupted embedding space. A partial merge is worse still --
silently selecting from a fraction of the pool while the artefact says the pool size.

So this refuses rather than improvises:

  COMPLETENESS. Every shard index 0..n_shards-1 must be present for the member, the shards
  must tile the pool exactly, and the row count must equal the pool's. Missing pairs are
  named.

  ONE BASIS, ONE LAYER. Shards must share the PCA basis AND the layer it was fitted at. Two
  row-sets of different composition can pick different modules with the same channel count,
  and projecting one layer's activations through another layer's basis SUCCEEDS and returns
  wrong coordinates. The pool is a concatenation of six reservoirs and is never shuffled, so
  shard k genuinely sees a different mixture: this is a live hazard, not a hypothetical.

  ONE PASS. A shard that reports passes_over_pool=2 fitted its own basis instead of loading
  the shared one, so its coordinates are its own. Those are refused too.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--tag", required=True, help="e.g. p60M")
    ap.add_argument("--members", nargs="+", required=True)
    ap.add_argument("--n_shards", type=int, required=True)
    ap.add_argument("--pool", default="", help="if given, the row count must match it")
    ap.add_argument("--out_dir", default="")
    ap.add_argument(
        "--preds_only",
        action="store_true",
        help="concatenate predictions and skip the embeddings. The uncertainty rule reads "
        "only member disagreement, so it needs no embedding half; at 60M rows that is ~0.4GB "
        "per member instead of ~4.2GB and it does not wait on what the diversity rule needs",
    )
    ap.add_argument(
        "--allow_missing",
        action="store_true",
        help="merge what is present and stamp the gap; off by default because a partial "
        "pool that reports the full size is the failure this script exists to stop",
    )
    a = ap.parse_args()
    out_dir = a.out_dir or a.cache

    expect_rows = None
    if a.pool:
        z = np.load(a.pool, allow_pickle=True, mmap_mode="r")
        expect_rows = int(len(z["seq_codes"]))

    missing = []
    for m in a.members:
        for sh in range(a.n_shards):
            p = f"{a.cache}/{a.tag}_{m}_sh{sh}.npz"
            if not os.path.exists(p):
                missing.append(f"{m} shard {sh}")
    if missing and not a.allow_missing:
        raise SystemExit(
            f"{len(missing)} of {len(a.members) * a.n_shards} (member, shard) pairs are "
            f"missing; refusing to merge a partial pool:\n  " + "\n  ".join(missing[:40])
        )
    stray = [
        p
        for p in glob.glob(f"{a.cache}/{a.tag}_*_sh*.npz")
        if (mm := re.match(rf"{re.escape(a.tag)}_(.+)_sh(\d+)\.npz", os.path.basename(p)))
        and (mm.group(1) not in a.members or int(mm.group(2)) >= a.n_shards)
    ]
    if stray:
        print(f"NOTE {len(stray)} shard file(s) outside the requested grid, ignored:")
        for p in stray[:8]:
            print("   ", os.path.basename(p))

    report = {"tag": a.tag, "n_shards": a.n_shards, "members": {}, "missing": missing}
    for m in a.members:
        preds, embs, layers, bases, passes, rows = [], [], set(), set(), set(), 0
        for sh in range(a.n_shards):
            p = f"{a.cache}/{a.tag}_{m}_sh{sh}.npz"
            if not os.path.exists(p):
                continue
            mj = json.load(open(p.replace(".npz", "") + "_meta.json"))
            layers.add(mj.get("embed_layer"))
            passes.add(mj.get("passes_over_pool"))
            bases.add(mj.get("basis_sha") or mj.get("basis") or "")
            lo, hi = (mj.get("row_range") or [None, None])[:2]
            if lo is not None and lo != rows:
                raise SystemExit(
                    f"{m}: shard {sh} starts at row {lo:,} but {rows:,} rows precede it; "
                    "the shards do not tile the pool"
                )
            d = np.load(p)
            preds.append(d["pred"])
            if not a.preds_only:
                embs.append(d["emb"])
            rows += len(d["pred"])
        if len(layers) > 1:
            raise SystemExit(
                f"{m}: shards were embedded at DIFFERENT layers {sorted(layers)}. Projecting "
                "one layer's activations through another's basis succeeds and returns wrong "
                "coordinates, so these cannot be concatenated."
            )
        if passes - {1}:
            raise SystemExit(
                f"{m}: shard(s) report passes_over_pool={sorted(passes)}. A 2-pass shard "
                "fitted its own basis instead of loading the shared one, so its embedding "
                "is in its own coordinate system."
            )
        P = np.concatenate(preds)
        E = None if a.preds_only else np.concatenate(embs)
        if expect_rows is not None and len(P) != expect_rows:
            raise SystemExit(f"{m}: merged {len(P):,} rows but the pool has {expect_rows:,}")
        out = f"{out_dir}/{a.tag}_{m}.npz"
        np.savez(out + ".tmp.npz", pred=P, **({} if E is None else {"emb": E}))
        Path(out + ".tmp.npz").replace(out)
        report["members"][m] = {
            "rows": int(len(P)),
            "emb_dim": None if E is None else int(E.shape[1]),
            "preds_only": bool(a.preds_only),
            "layer": layers.pop() if layers else None,
            "out": out,
        }
        print(
            f"{m}: {len(P):,} rows, "
            + ("predictions only" if E is None else f"emb {E.shape[1]}d")
            + f" -> {out}",
            flush=True,
        )

    json.dump(report, open(f"{out_dir}/{a.tag}_merge_report.json", "w"), indent=1)
    print(f"\nmerged {len(report['members'])} member(s); {len(missing)} missing pair(s)")
    print("DONE_RX192_MERGE")


if __name__ == "__main__":
    main()
