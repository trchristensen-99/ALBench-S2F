"""Retrain the loop's best 300k architectures under the tuned MPRA-LegNet recipe (arm c1).

WHY: at D=300k the loop's best of 273 searched architectures scores 0.9485 genomic r against
0.9622 for the MEDIAN tuned MPRA-LegNet seed. That deficit has two possible causes and the
archive cannot separate them, because the loop's models differ from the LegNet bank in the
architecture AND in how they were trained. This arm holds the training constant and varies
only the architecture: the loop's own top-k designs, rebuilt from the source stored in their
meta, trained with the bank's recipe and the bank's reverse-complement protocol. If they rise
toward 0.962 the deficit is the RECIPE; if they stay near 0.948 it is the ARCHITECTURE.

Two things it must not get wrong:
  * the architecture is read from the stored `source` field, never re-derived from the idea
    text -- a re-derived model is a different model and would answer a different question;
  * seeds are offset into a range no earlier arm used (SEED0 below), so this is an independent
    draw rather than a partial replay of the runs it is compared against.

Selected by VALIDATION Pearson, never by test.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from glob import glob
from pathlib import Path

import numpy as np

from albench.core.paths import REPO_ROOT

REPO = str(REPO_ROOT)
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "experiments"))

from albench.arch_search.arch_autoresearch import pear, predict_rc, train_one  # noqa: E402
from albench.arch_search.flank_context import wide_onehot  # noqa: E402
from albench.arch_search.flank_context import wrap as wrap_ctx  # noqa: E402
from albench.arch_search.harness_standard import FLANK_CTX, SHIFT_MAX  # noqa: E402
from albench.arch_search.validate import build_and_check  # noqa: E402

# Disjoint from every seed already on disk: the loop used 1000-1028, the pb89 LegNet pilots
# 89100001-89300003, so nothing collides and the arm is an independent draw.
SEED0 = 7710001


def pick_top(cells_glob: str, k: int, suffix: str = "_d300000") -> list[dict]:
    """The k best DISTINCT architectures by validation Pearson.

    Distinct by source hash, not by idea text: two proposals can carry different one-line
    ideas and the same network, and spending a third of the arm on one design twice would
    make the per-architecture means mean less than they appear to.
    """
    rows = []
    for cell in sorted(glob(cells_glob)):
        if not os.path.isdir(cell) or not os.path.basename(cell).endswith(suffix):
            continue
        for mp in sorted(glob(os.path.join(cell, "*_meta.json"))):
            npz = mp.replace("_meta.json", ".npz")
            if not os.path.exists(npz):
                continue
            try:
                m = json.load(open(mp))
            except Exception as e:  # noqa: BLE001
                print(f"  [skip] {mp}: {e}")
                continue
            if m.get("strategy") != "arch_search" or m.get("val_pearson") is None:
                continue
            src = m.get("source")
            if not src:
                print(
                    f"  [NO SOURCE] {os.path.basename(cell)}/{m.get('model_id')} -- cannot rebuild"
                )
                continue
            m["_cell"] = os.path.basename(cell)
            m["_sha"] = hashlib.sha1(src.strip().encode()).hexdigest()[:12]
            rows.append(m)
    rows.sort(key=lambda m: -float(m["val_pearson"]))
    out, seen = [], set()
    for m in rows:
        if m["_sha"] in seen:
            continue
        seen.add(m["_sha"])
        out.append(m)
        if len(out) >= k:
            break
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells_glob", default="/grid/koo/home/christen/nov25_extra/outputs/ar129/*")
    ap.add_argument("--reservoir_cache", required=True)
    ap.add_argument("--D", type=int, default=300000)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--max_min", type=float, default=330.0)
    ap.add_argument("--task", type=int, default=-1, help="array index; -1 runs every job in series")
    ap.add_argument(
        "--smoke", type=int, default=0, help="override epochs, for the end-to-end check"
    )
    args = ap.parse_args()

    from scaling_hp_search import (
        _atomic_savez,
        _atomic_write_text,
        load_all_test_sets,
        load_chr_test_genomic,
        load_chr_train_pool,
    )

    os.makedirs(args.out_dir, exist_ok=True)
    tc = {
        "optimizer": "adamw",
        "lr": 0.01,
        "weight_decay": 0.05,
        "batch_size": 1024,
        "epochs": args.smoke or 300,
        "lr_schedule": "onecycle",
    }
    # The wide path shifts the window over REAL plasmid bases inside the wrapper, so the
    # tensor-level shift inside train_one has to be off or the window moves twice.
    os.environ["AL_SHIFT_MAX"] = "0"
    for k, v in (("AL_ONECYCLE_FULL", "1"), ("AL_RC_MODE", "aug")):
        if os.environ.get(k) != v:
            raise SystemExit(f"{k} must be {v!r} for this arm (got {os.environ.get(k)!r})")

    top = pick_top(args.cells_glob, args.k)
    print(f"top {len(top)} architectures by VAL pearson:", flush=True)
    for i, m in enumerate(top):
        print(
            f"  A{i} {m['_cell']}/{m['model_id']} val={m['val_pearson']:.4f} "
            f"test={m.get('test_oracle_pearson', float('nan')):.4f} {m['n_params']:,}p "
            f"recipe={m.get('train_config')}  {str(m.get('idea'))[:70]}",
            flush=True,
        )
    _atomic_write_text(
        Path(args.out_dir) / "selection.json",
        json.dumps(
            [
                {
                    k: m[k]
                    for k in (
                        "_cell",
                        "model_id",
                        "val_pearson",
                        "test_oracle_pearson",
                        "n_params",
                        "idea",
                        "train_config",
                        "seed",
                        "_sha",
                    )
                }
                for m in top
            ],
            indent=2,
            default=str,
        ),
    )

    jobs = [(i, s) for i in range(len(top)) for s in range(args.seeds)]
    jobs = jobs if args.task < 0 else [jobs[args.task]]
    if not jobs:
        raise SystemExit("no jobs")

    tr_s, tr_y, va_s, va_y = load_chr_train_pool(
        args.D,
        ref_only=True,
        val_frac=0.1,
        seed=0,
        reservoir_cache=args.reservoir_cache,
        chr_val=True,
    )
    te_s, te_oracle, te_true = load_chr_test_genomic()
    tests = load_all_test_sets()
    F, S = FLANK_CTX, SHIFT_MAX

    def enc(seqs):
        return wide_onehot(seqs, F + S)

    Xtr, ytr = enc(tr_s), np.asarray(tr_y, np.float32)
    Xva, yva = enc(va_s), np.asarray(va_y, np.float32)
    Xte = enc(te_s)
    Xsets = {k: enc(v[0]) for k, v in tests.items()}
    print(
        f"  train={len(tr_s):,} val={len(va_s):,} test={len(te_s):,} evals={len(tests)} F={F} S={S}",
        flush=True,
    )
    labels = {"val_labels": yva, "test_oracle": te_oracle, "test_true": te_true}
    for k, v in tests.items():
        labels[f"oracle_{k}"] = v[1]
    _atomic_savez(Path(args.out_dir) / "labels.npz", **labels)

    import torch

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    for ai, si in jobs:
        m = top[ai]
        mid = f"c1_a{ai:02d}_s{si}"
        if (Path(args.out_dir) / f"{mid}_meta.json").exists():
            print(f"  {mid} already done", flush=True)
            continue
        seed = SEED0 + ai * 10 + si
        model, verdict = build_and_check(m["source"], seq_len=200 + 2 * F, max_params=40_000_000)
        if model is None:
            _atomic_write_text(
                Path(args.out_dir) / f"{mid}_FAILED.json",
                json.dumps(
                    {
                        "stage": "build",
                        "reason": verdict.reason,
                        "src_model": m["model_id"],
                        "cell": m["_cell"],
                    },
                    indent=2,
                ),
            )
            print(f"  {mid} BUILD FAILED: {verdict.reason}", flush=True)
            continue
        torch.manual_seed(seed)
        np.random.seed(seed)
        t0 = time.time()
        model, info, used = train_one(
            wrap_ctx(model, F, S), Xtr, ytr, Xva, yva, tc, max_sec=args.max_min * 60
        )
        if model is None:
            _atomic_write_text(
                Path(args.out_dir) / f"{mid}_FAILED.json",
                json.dumps(
                    {
                        "stage": "train",
                        "reason": str(info.get("error")),
                        "src_model": m["model_id"],
                        "cell": m["_cell"],
                    },
                    indent=2,
                ),
            )
            print(f"  {mid} TRAIN FAILED: {info.get('error')}", flush=True)
            continue
        res = {"val_pred": predict_rc(model, Xva), "test_pred": predict_rc(model, Xte)}
        for k, Xk in Xsets.items():
            res[f"test_pred_{k}"] = predict_rc(model, Xk)
        bad = [
            k for k, v in res.items() if (not np.isfinite(v).all()) or float(np.abs(v).max()) > 1e3
        ]
        if bad:
            _atomic_write_text(
                Path(args.out_dir) / f"{mid}_FAILED.json",
                json.dumps(
                    {
                        "stage": "predict",
                        "reason": f"exploded on {bad[0]}",
                        "src_model": m["model_id"],
                        "cell": m["_cell"],
                    },
                    indent=2,
                ),
            )
            print(f"  {mid} EXPLODED on {bad[0]}", flush=True)
            continue
        vr, r = pear(res["val_pred"], yva), pear(res["test_pred"], te_oracle)
        meta = {
            "model_id": mid,
            "strategy": "arch_search",
            "round": 0,
            "arm": "c1_recipe_control",
            "idea": m.get("idea"),
            "n_params": verdict.n_params,
            "train_config": tc,
            "seed": seed,
            "optimizer_used": used,
            "val_pearson": vr,
            "best_val_pearson": vr,
            "test_oracle_pearson": r,
            "val_mse": info.get("best_val_mse"),
            "epochs_trained": info.get("epochs_trained"),
            "train_time_sec": time.time() - t0,
            "gpu": gpu,
            "source": m["source"],
            "source_of": {
                "cell": m["_cell"],
                "model_id": m["model_id"],
                "orig_val_pearson": m["val_pearson"],
                "orig_test_oracle_pearson": m.get("test_oracle_pearson"),
                "orig_train_config": m.get("train_config"),
                "orig_seed": m.get("seed"),
                "source_sha1_12": m["_sha"],
            },
            "harness": {
                "AL_RC_MODE": "aug",
                "AL_ONECYCLE_FULL": "1",
                "AL_SHIFT_MAX": "0",
                "AL_RECIPE_MODE": "tuned",
                "flank_ctx": F,
                "shift_max": S,
            },
        }
        _atomic_savez(
            Path(args.out_dir) / f"{mid}.npz",
            **{k: np.asarray(x, np.float32) for k, x in res.items()},
        )
        _atomic_write_text(
            Path(args.out_dir) / f"{mid}_meta.json", json.dumps(meta, indent=2, default=str)
        )
        print(
            f"  {mid} r={r:.4f} val={vr:.4f} (was val={m['val_pearson']:.4f}) "
            f"{verdict.n_params:,}p {info.get('epochs_trained')}ep {(time.time() - t0) / 60:.1f}min",
            flush=True,
        )
    print("DONE_C1", flush=True)


if __name__ == "__main__":
    main()
