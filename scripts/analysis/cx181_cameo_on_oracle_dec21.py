"""CAMEO's architectures, trained on OUR oracle landscape at D=300k (crossover arm cx181, direction a).

WHY: CAMEO reports ~0.90 test Pearson at 10.8M parameters and our tuned MPRA-LegNet reports
0.9705, and the two numbers have never been in the same column. They differ in the architecture
AND in the label landscape: CAMEO regresses the measured Gosai log2FC in three cells, we regress
oracle_v3 ensemble labels on genomic sequence. Neither comparison tells us whether their
architecture is worth lifting into our pipeline. This arm holds our data, our recipe, our input
standard and our test set fixed and varies only the architecture, so the CAMEO designs drop
straight into the A1 table beside the loop's stack (0.9637) and tuned LegNet (0.9705).

The harness is deliberately the one arm c1 already uses -- build_and_check / wrap / train_one /
predict_rc under AL_ONECYCLE_FULL=1, AL_RC_MODE=aug, AL_SHIFT_MAX=0 -- because the numbers this
arm is read against were produced by it. A faster loop of my own would measure the loop.

What this arm is NOT: it is not CAMEO's recipe. Their reported scores come from a student-t /
heteroscedastic loss with manifold mixup and, for the pair-pool model, a VAT term, all of which
read state their forward() stashes on the torch module. We train under plain MSE with the mixing
switched off (cx179 asserts it really is off), so these numbers are what their ARCHITECTURE is
worth on our data, not what their published pipeline is worth. That distinction is stamped into
every artefact.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from albench.core.paths import REPO_ROOT

REPO = str(REPO_ROOT)
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "experiments"))
sys.path.insert(0, os.path.join(REPO, "scripts", "analysis"))

from cx179_model_heads_dec21 import build_cameo, build_legnet  # noqa: E402

from albench.arch_search.arch_autoresearch import pear, predict_rc, train_one  # noqa: E402
from albench.arch_search.flank_context import wide_onehot  # noqa: E402
from albench.arch_search.flank_context import wrap as wrap_ctx  # noqa: E402
from albench.arch_search.harness_standard import FLANK_CTX, SHIFT_MAX  # noqa: E402

# Disjoint from every seed on disk: the loop used 1000-1028, c1 used 7710001+, mc180 18010000+.
SEED0 = 8810001

LEGNET_ARCH = dict(
    in_ch=4,
    stem_ch=64,
    stem_ks=11,
    ef_ks=9,
    ef_block_sizes=[80, 96, 112, 128],
    pool_sizes=[2, 2, 2, 2],
    resize_factor=4,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True, help="cameo_arch_pack.json from cx180")
    ap.add_argument("--reservoir_cache", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--D", type=int, default=300000)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--max_min", type=float, default=300.0)
    ap.add_argument("--task", type=int, default=-1)
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument(
        "--epochs",
        type=int,
        default=300,
        help="OneCycle length. 300 is the tuned 300k recipe, measured on a 1.3M LegNet; a 10.8M "
        "model cannot finish 300 epochs inside any sane wall clock, and a OneCycle cut off "
        "part-way never anneals, so the weights kept are from a high-LR phase. Set this so the "
        "schedule COMPLETES, and hold it identical across every architecture in the arm.",
    )
    ap.add_argument(
        "--with_legnet",
        action="store_true",
        help="also train the tuned LegNet here, as an in-arm control for the harness",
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
        "epochs": args.smoke or args.epochs,
        "lr_schedule": "onecycle",
    }
    # The wrapper shifts the window over REAL plasmid bases, so the tensor-level shift inside
    # train_one must be off or the window moves twice.
    os.environ["AL_SHIFT_MAX"] = "0"
    for k, v in (("AL_ONECYCLE_FULL", "1"), ("AL_RC_MODE", "aug")):
        if os.environ.get(k) != v:
            raise SystemExit(f"{k} must be {v!r} for this arm (got {os.environ.get(k)!r})")

    pack = json.load(open(args.pack))
    entries = list(pack["models"])
    if args.with_legnet:
        entries.append({"key": "legnet_tuned", "cameo_id": "legnet", "source": None})

    jobs = [(i, s) for i in range(len(entries)) for s in range(args.seeds)]
    jobs = jobs if args.task < 0 else ([jobs[args.task]] if args.task < len(jobs) else [])
    if not jobs:
        raise SystemExit(f"no job at task {args.task} (have {len(entries) * args.seeds})")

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

    Xtr, ytr = wide_onehot(tr_s, F + S), np.asarray(tr_y, np.float32)
    Xva, yva = wide_onehot(va_s, F + S), np.asarray(va_y, np.float32)
    Xte = wide_onehot(te_s, F + S)
    Xsets = {k: wide_onehot(v[0], F + S) for k, v in tests.items()}
    print(
        f"  train={len(tr_s):,} val={len(va_s):,} test={len(te_s):,} evals={len(tests)} F={F} S={S}",
        flush=True,
    )
    labels = {"val_labels": yva, "test_oracle": te_oracle, "test_true": te_true}
    for k, v in tests.items():
        labels[f"oracle_{k}"] = v[1]
    lp = Path(args.out_dir) / "labels.npz"
    if not lp.exists():
        _atomic_savez(lp, **labels)

    import torch

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    for ei, si in jobs:
        e = entries[ei]
        mid = f"cx181_{e['key']}_s{si}"
        if (Path(args.out_dir) / f"{mid}_meta.json").exists():
            print(f"  {mid} already done", flush=True)
            continue
        seed = SEED0 + ei * 10 + si
        try:
            if e["key"] == "legnet_tuned":
                model, binfo = build_legnet(REPO, 1, LEGNET_ARCH)
            else:
                model, binfo = build_cameo(e, 1, seq_len=200 + 2 * F)
        except SystemExit as err:
            _atomic_write_text(
                Path(args.out_dir) / f"{mid}_FAILED.json",
                json.dumps({"stage": "build", "reason": str(err), "key": e["key"]}, indent=2),
            )
            print(f"  {mid} BUILD FAILED: {err}", flush=True)
            continue
        print(f"  {mid}: {binfo['n_params']:,} params, out {binfo['out_shape']}", flush=True)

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
                    {"stage": "train", "reason": str(info.get("error")), "key": e["key"]}, indent=2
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
                json.dumps({"stage": "predict", "reason": f"exploded on {bad[0]}"}, indent=2),
            )
            print(f"  {mid} EXPLODED on {bad[0]}", flush=True)
            continue
        vr, r = pear(res["val_pred"], yva), pear(res["test_pred"], te_oracle)
        ep = info.get("epochs_trained")
        meta = {
            "model_id": mid,
            "strategy": "arch_search",
            "arm": "cx181_cameo_arch_on_oracle",
            "architecture_from": {
                "study": e.get("study"),
                "cameo_id": e.get("cameo_id"),
                "cameo_name": e.get("cameo_name"),
                "cameo_class": e.get("cameo_class"),
                "cameo_test_pearson_mean": e.get("cameo_test_pearson_mean"),
                "cameo_train_rows": e.get("cameo_train_rows"),
                "source_sha1_12": e.get("source_sha1_12"),
            },
            "build": binfo,
            "n_params": binfo["n_params"],
            "train_config": tc,
            "seed": seed,
            "optimizer_used": used,
            "val_pearson": vr,
            "test_oracle_pearson": r,
            "val_mse": info.get("best_val_mse"),
            "epochs_trained": ep,
            "epochs_requested": tc["epochs"],
            "truncated_by_time": bool(ep is not None and ep < tc["epochs"]),
            "train_time_sec": time.time() - t0,
            "max_min": args.max_min,
            "gpu": gpu,
            "D": args.D,
            "labels": "oracle_v3 ensemble, K562, genomic reservoir",
            "recipe_note": (
                "plain MSE, manifold mixup forced off; CAMEO's published scores use a "
                "student-t/heteroscedastic loss with mixup (and VAT for the pair-pool model), "
                "so this is the architecture on our data, not their pipeline"
            ),
            "epoch_budget_note": (
                f"OneCycle over {tc['epochs']} epochs. The tuned 300k recipe is 300, measured on "
                "a 1.3M LegNet; these models are up to 10.8M and cannot complete 300 epochs in "
                "any sane wall clock. The budget is held IDENTICAL across every architecture in "
                "this arm so the comparison between them is clean, and --with_legnet trains the "
                "reference at the same budget. A number here is therefore comparable within the "
                "arm, and comparable to the A1 table only with this caveat stated."
            ),
            "harness": {
                "AL_RC_MODE": "aug",
                "AL_ONECYCLE_FULL": "1",
                "AL_SHIFT_MAX": "0",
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
            f"  {mid} r={r:.4f} val={vr:.4f} {binfo['n_params']:,}p "
            f"{ep}/{tc['epochs']}ep {(time.time() - t0) / 60:.1f}min"
            + ("  [TRUNCATED BY TIME]" if meta["truncated_by_time"] else ""),
            flush=True,
        )
    print("DONE_CX181", flush=True)


if __name__ == "__main__":
    main()
