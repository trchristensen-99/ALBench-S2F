#!/usr/bin/env python
"""Out-of-fold predictions over the whole 856,252-row oracle pool, one cell at a time (arm ox191).

WHY this is not just a read of `fold_*/test_predictions.npz`: that file is written by the
training script's own test pass, which scores a single strand. Every label this study
actually uses is RC-averaged, and the two differ. Reusing the training artefact would put a
strand-averaged column next to a single-strand one, which is the same class of mistake as
mixing in-sample and out-of-fold routings -- the offset lands entirely in their difference.

ONE routing, for every row and every cell: the row is scored by the single fold model whose
TEST fold it sits in, under the unmasked shared chromosome map. That map has no -1, so every
pool row gets a model that never trained on it, including the rows SK-N-SH drops from
training for unreliable replicates -- those are out-of-sample for all ten folds, and routing
them to one model rather than to the ten-model mean is what keeps the column homogeneous.

    --cell sknsh --fold-id $SLURM_ARRAY_TASK_ID     # array 0-9, GPU
    --stage merge --cell sknsh                      # CPU
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

N_FOLDS = 10
ORACLE_DIR = {
    "k562": REPO / "outputs" / "oracle_v3" / "s2",
    "hepg2": REPO / "outputs" / "oracle_v3_hepg2" / "s2",
    "sknsh": REPO / "outputs" / "oracle_v3_sknsh" / "s2",
}
ROUTE_MAP = REPO / "data" / "k562" / "oracle_poolmap_v2.npy"


def _pool():
    from scripts.build_full_oracle_cache import load_all_sequences

    seqs, _ = load_all_sequences()
    route = np.load(ROUTE_MAP)
    if len(seqs) != len(route):
        raise ValueError(f"pool/route mismatch {len(seqs)} vs {len(route)}")
    if route.min() < 0:
        raise ValueError("the routing map has unassigned rows; it must cover the whole pool")
    return seqs, route


def stage_predict(args) -> None:
    from scripts.label_pool_multicell import _Engine, encode_indices

    k = int(args.fold_id)
    out_path = args.out_dir / f"oof_{args.cell}_fold_{k}.npz"
    if out_path.exists() and not args.overwrite:
        print(f"SKIP: {out_path} exists", flush=True)
        return

    seqs, route = _pool()
    sel = np.where(route == k)[0]
    print(f"[{args.cell} fold {k}] {len(sel):,} rows held out by this fold", flush=True)

    idx = encode_indices([str(seqs[i]) for i in sel], "context")
    ckpt = ORACLE_DIR[args.cell] / f"fold_{k}" / "best_model" / "checkpoint"
    if not ckpt.exists():
        raise FileNotFoundError(ckpt)
    engine = _Engine(chunk=args.batch_size)
    pred = engine.predict_fold(ckpt, idx)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        idx=sel.astype(np.int64),
        pred=pred.astype(np.float32),
        fold_id=np.int64(k),
    )
    print(f"[{args.cell} fold {k}] saved {out_path}", flush=True)


def stage_merge(args) -> None:
    seqs, route = _pool()
    n = len(route)
    pred = np.full(n, np.nan, dtype=np.float32)
    owner = np.full(n, -1, dtype=np.int8)
    for k in range(N_FOLDS):
        p = args.out_dir / f"oof_{args.cell}_fold_{k}.npz"
        if not p.exists():
            raise FileNotFoundError(f"{p} missing -- fold {k} has not been scored")
        z = np.load(p)
        pred[z["idx"]] = z["pred"]
        owner[z["idx"]] = k
    missing = int((owner < 0).sum())
    if missing:
        raise ValueError(f"{missing:,} pool rows have no out-of-fold prediction")
    out = args.out_dir / f"oof_{args.cell}_pool.npz"
    np.savez_compressed(out, pred=pred, owner_fold=owner, route=route.astype(np.int8))
    (args.out_dir / f"oof_{args.cell}_pool.json").write_text(
        json.dumps(
            {
                "cell": args.cell,
                "oracle_dir": str(ORACLE_DIR[args.cell]),
                "n": int(n),
                "routing": (
                    "out-of-fold: each row scored by the ONE fold model whose test fold it "
                    "sits in, under data/k562/oracle_poolmap_v2.npy. Forward + "
                    "reverse-complement mean, 600 bp context window, no shift."
                ),
                "per_fold_n": np.bincount(owner, minlength=N_FOLDS).tolist(),
            },
            indent=2,
        )
    )
    print(f"[merge] {args.cell}: {n:,} rows -> {out}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["predict", "merge"], default="predict")
    ap.add_argument("--cell", choices=sorted(ORACLE_DIR), required=True)
    ap.add_argument("--fold-id", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    (stage_predict if a.stage == "predict" else stage_merge)(a)
