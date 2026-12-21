"""OUR architectures on the EXPERIMENTAL landscape, at 2 and 3 heads (crossover cx182, direction b + head count).

WHY, direction b: the other half of the crossover. cx181 puts CAMEO's architectures on our
oracle labels; this puts the eight architectures the c1 arm selected -- plus tuned MPRA-LegNet
as the bridge -- on the REAL Gosai measurements, so they sit in CAMEO's own column instead of
being compared across two label scales that differ by a measured +0.053 to +0.060 offset.

WHY the head count: our planned library measures K562 and HepG2; CAMEO trained on three cells.
The rows are identical either way, so there is no sampling imbalance -- but the LOSS is not
identical. Three equally weighted MSE terms put 1/3 of the gradient on K562; two put 1/2. The
third cell is therefore either a useful auxiliary task or capacity and gradient spent
elsewhere, and only a paired run on the same rows can say which.

The cheap alternative is measured properly rather than assumed. A 3-head model can simply have
its two relevant outputs read off, which costs no training at all -- but the 2-head model picks
its best epoch by validation r over two cells and the 3-head model over three, so reading off
the 3-head model's columns at ITS chosen epoch compares two different selection rules as well
as two head counts. This script therefore keeps two checkpoints per run: the best epoch by mean
validation r over every trained head, and the best epoch by mean validation r over K562+HepG2
alone. The second is the honest read-off, and for a 2-head run the two coincide (asserted).

Data: the join published by arm mc180 (outputs/mc180/mc180_data.npz) is used as-is and never
re-derived -- it joins on the exact 200-bp string at rate 1.00 on train, and re-deriving it
would risk two arms training on two different row sets. Rows are filtered to lfcSE <= 1 in all
three cells (93.9% of rows; the dropped rows are 4-6x noisier and slightly MORE active, so the
filter mildly depletes high activity -- --no_filter runs the control that measures that).

The training loop is mc180's, unchanged in every respect that could move a number: the same
vectorised wide encoding checked against flank_context.wide_onehot, the same +-10 shift over
real plasmid bases, the same RC augmentation and RC-averaged prediction, the same OneCycle
recipe. Only the architecture and the width of the head vary.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

CELLS = ("K562", "HepG2", "SKNSH")
PAIR = ("K562", "HepG2")
CFGS = {
    "e300_wd05": dict(batch=1024, epochs=300, max_lr=0.01, wd=0.05),
    "e200_wd05": dict(batch=1024, epochs=200, max_lr=0.01, wd=0.05),
}
LEGNET_ARCH = dict(
    in_ch=4,
    stem_ch=64,
    stem_ks=11,
    ef_ks=9,
    ef_block_sizes=[80, 96, 112, 128],
    pool_sizes=[2, 2, 2, 2],
    resize_factor=4,
)
SEED0 = 8820001

_LUT = np.full(256, 255, np.uint8)
for _i, _c in enumerate("ACGT"):
    _LUT[ord(_c)] = _i
    _LUT[ord(_c.lower())] = _i


def wide_onehot_fast(seqs, margin: int) -> np.ndarray:
    """(N, 4, 200 + 2*margin) uint8, identical to flank_context.wide_onehot but vectorised."""
    from albench.arch_search.plasmid_flank import DOWNSTREAM_FULL, UPSTREAM_FULL

    if margin > len(UPSTREAM_FULL):
        raise ValueError(f"margin {margin} exceeds the {len(UPSTREAM_FULL)} stored flank bases")
    core = np.frombuffer(
        "".join(str(s)[:200].ljust(200, "N") for s in seqs).encode("ascii"), np.uint8
    )
    core = _LUT[core].reshape(len(seqs), 200)
    X = np.zeros((len(seqs), 4, 200 + 2 * margin), np.uint8)
    rows, cols = np.nonzero(core < 4)
    X[rows, core[rows, cols], margin + cols] = 1
    if margin:
        for s, off in ((UPSTREAM_FULL[-margin:], 0), (DOWNSTREAM_FULL[:margin], 200 + margin)):
            b = _LUT[np.frombuffer(s.encode("ascii"), np.uint8)]
            X[:, b, off + np.arange(margin)] = 1
    return X


def pear(a, b) -> float:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3 or a[m].std() == 0 or b[m].std() == 0:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def load_loop_archs(loop_bin: str, cells_glob: str, k: int, selection: str | None):
    """The same k architectures arm c1 selected, read through c1's own picker.

    Re-deriving the shortlist from the idea text would silently select different networks; this
    imports the picker and then asserts the source hashes against c1's published selection.json.
    """
    spec = importlib.util.spec_from_file_location(
        "retrain_top8", str(Path(loop_bin) / "retrain_top8.py")
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["retrain_top8"] = mod
    spec.loader.exec_module(mod)
    top = mod.pick_top(cells_glob, k)
    if selection:
        want = [r["_sha"] for r in json.load(open(selection))]
        got = [m["_sha"] for m in top]
        if got != want:
            raise SystemExit(
                f"architecture shortlist does not match c1's selection.json:\n  want {want}\n  got  {got}"
            )
        print(f"  shortlist matches {selection} ({len(want)} architectures)", flush=True)
    return top


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--data", required=True, help="mc180_data.npz (the published join)")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--loop_bin", default="/grid/koo/home/christen/nov25_extra/bin")
    ap.add_argument("--cells_glob", default="/grid/koo/home/christen/nov25_extra/outputs/ar129/*")
    ap.add_argument("--selection", default=None, help="c1 selection.json, to assert the shortlist")
    ap.add_argument(
        "--pack", default=None, help="cameo_arch_pack.json, to add CAMEO archs here too"
    )
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--heads", type=int, default=3, choices=(2, 3))
    ap.add_argument("--D", type=int, default=300000)
    ap.add_argument("--data_seed", type=int, default=0, help="fixes the row subset across arms")
    ap.add_argument("--cfg", default="e300_wd05", choices=sorted(CFGS))
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--task", type=int, default=-1)
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max_min", type=float, default=300.0)
    ap.add_argument(
        "--no_filter",
        action="store_true",
        help="control: keep rows whose lfcSE exceeds 1, to measure what the filter costs",
    )
    ap.add_argument(
        "--sknsh_weight",
        type=float,
        default=1.0,
        help="3-head only: down-weight the third cell's MSE term to separate the auxiliary "
        "task from the gradient share it takes",
    )
    a = ap.parse_args()
    sys.path.insert(0, a.repo)
    sys.path.insert(0, str(Path(a.repo) / "scripts" / "analysis"))

    import torch
    import torch.nn.functional as Fn
    from cx179_model_heads_dec21 import build_cameo, build_legnet, build_loop_arch

    from albench.arch_search.flank_context import wide_onehot
    from albench.arch_search.harness_standard import FLANK_CTX, INPUT_LEN, SHIFT_MAX

    F, S, W = FLANK_CTX, SHIFT_MAX, INPUT_LEN
    cfg = dict(CFGS[a.cfg])
    if a.smoke:
        cfg["epochs"] = a.smoke
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cells = list(CELLS[: a.heads])
    pair_idx = [cells.index(c) for c in PAIR]

    # ---- architectures ------------------------------------------------
    archs: list[dict] = [{"key": "legnet_tuned", "kind": "legnet"}]
    top = load_loop_archs(a.loop_bin, a.cells_glob, a.k, a.selection)
    for i, m in enumerate(top):
        archs.append(
            {
                "key": f"loop_a{i:02d}",
                "kind": "loop",
                "source": m["source"],
                "meta": {
                    "cell": m["_cell"],
                    "model_id": m["model_id"],
                    "idea": m.get("idea"),
                    "orig_val_pearson": m.get("val_pearson"),
                    "orig_test_oracle_pearson": m.get("test_oracle_pearson"),
                    "source_sha1_12": m["_sha"],
                },
            }
        )
    if a.pack:
        for e in json.load(open(a.pack))["models"]:
            archs.append({"key": f"cameo_{e['key']}", "kind": "cameo", "entry": e})

    jobs = [(i, s) for i in range(len(archs)) for s in range(a.seeds)]
    jobs = jobs if a.task < 0 else ([jobs[a.task]] if a.task < len(jobs) else [])
    if not jobs:
        raise SystemExit(f"no job at task {a.task} (have {len(archs) * a.seeds})")

    # ---- data ----------------------------------------------------------
    z = np.load(a.data, allow_pickle=True)
    if [str(c) for c in z["cells"]] != list(CELLS):
        raise SystemExit(
            f"cell order in the data file is {list(z['cells'])}, expected {list(CELLS)}"
        )
    tr_s, tr_y, tr_se = z["train_seqs"], np.asarray(z["train_y"], np.float32), z["train_se"]
    keep = np.ones(len(tr_s), bool) if a.no_filter else (np.asarray(tr_se) <= 1.0).all(axis=1)
    n_all, n_keep = len(tr_s), int(keep.sum())
    idx = np.nonzero(keep)[0]
    if a.D and a.D < len(idx):
        idx = np.random.default_rng(a.data_seed).choice(idx, a.D, replace=False)
        idx.sort()
    if a.limit:
        idx = idx[: a.limit]
    tr_s, tr_y = tr_s[idx], tr_y[idx][:, : a.heads]
    va_s, va_y = z["val_seqs"], np.asarray(z["val_y"], np.float32)[:, : a.heads]
    te_s, te_y = z["test_seqs"], np.asarray(z["test_y"], np.float32)[:, : a.heads]
    ta_s = z["testall_seqs"]
    row_sig = hash(idx.tobytes()) & 0xFFFFFFFF
    print(
        f"  rows {n_all:,} -> lfcSE filter {n_keep:,} ({n_keep / n_all:.4f}) -> D {len(idx):,} "
        f"(data_seed {a.data_seed}, signature {row_sig:08x})  heads {a.heads} {cells}",
        flush=True,
    )
    if not np.isfinite(tr_y).all():
        raise SystemExit("training labels contain non-finite values")

    dev = torch.device("cuda")
    gpu = torch.cuda.get_device_name(0)
    probe = [str(s) for s in tr_s[:256]]
    for m in (F, F + S):
        if not np.array_equal(wide_onehot_fast(probe, m).astype(np.float32), wide_onehot(probe, m)):
            raise SystemExit(f"vectorised encoder disagrees with wide_onehot at margin {m}")
    wide = torch.from_numpy(wide_onehot_fast(tr_s, F + S)).to(dev)
    va_x = torch.from_numpy(wide_onehot_fast(va_s, F)).to(dev)
    te_x = torch.from_numpy(wide_onehot_fast(te_s, F)).to(dev)
    ta_x = torch.from_numpy(wide_onehot_fast(ta_s, F)).to(dev)
    arW = torch.arange(W, device=dev)
    centred = torch.gather(wide[:8], 2, (S + arW)[None, None, :].expand(8, 4, -1))
    if not torch.equal(centred, torch.from_numpy(wide_onehot_fast(tr_s[:8], F)).to(dev)):
        raise SystemExit("the centred crop of the wide tensor is not the eval encoding")
    y_tr = torch.from_numpy(np.ascontiguousarray(tr_y)).to(dev)
    n_tr = len(tr_s)

    lw = torch.ones(a.heads, device=dev)
    if a.heads == 3 and a.sknsh_weight != 1.0:
        lw[2] = a.sknsh_weight
    lw_n = lw / lw.sum() * a.heads  # keep the loss scale comparable when a term is down-weighted

    for ai, si in jobs:
        arch = archs[ai]
        tag = f"cx182_{arch['key']}_h{a.heads}"
        if a.sknsh_weight != 1.0:
            tag += f"_sw{a.sknsh_weight:g}"
        if a.no_filter:
            tag += "_nofilt"
        name = f"{tag}_s{si}"
        if (out / f"{name}_meta.json").exists():
            print(f"  {name} already done", flush=True)
            continue
        seed = SEED0 + ai * 100 + si * 10 + a.heads
        torch.manual_seed(seed)
        np.random.seed(seed % (2**32))
        torch.cuda.manual_seed_all(seed)
        try:
            if arch["kind"] == "legnet":
                model, binfo = build_legnet(a.repo, a.heads, LEGNET_ARCH)
            elif arch["kind"] == "cameo":
                model, binfo = build_cameo(arch["entry"], a.heads, seq_len=W)
            else:
                model, binfo = build_loop_arch(arch["source"], a.heads, seq_len=W)
                if model is None:
                    (out / f"{name}_FAILED.json").write_text(
                        json.dumps({"stage": "build", **binfo}, indent=2)
                    )
                    print(f"  {name} BUILD FAILED: {binfo.get('reason')}", flush=True)
                    continue
        except SystemExit as err:
            (out / f"{name}_FAILED.json").write_text(
                json.dumps({"stage": "build", "reason": str(err)}, indent=2)
            )
            print(f"  {name} BUILD FAILED: {err}", flush=True)
            continue
        model = model.to(dev)
        with torch.no_grad():
            shp = tuple(model(va_x[:4].float()).shape)
        if shp != (4, a.heads):
            (out / f"{name}_FAILED.json").write_text(
                json.dumps(
                    {"stage": "probe", "reason": f"output {shp} != {(4, a.heads)}"}, indent=2
                )
            )
            print(f"  {name} PROBE FAILED: output {shp}", flush=True)
            continue
        n_params = sum(p.numel() for p in model.parameters())

        bs, epochs = cfg["batch"], cfg["epochs"]
        steps_pe = -(-n_tr // bs)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["max_lr"] / 25, weight_decay=cfg["wd"])
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt,
            max_lr=cfg["max_lr"],
            three_phase=False,
            total_steps=epochs * steps_pe,
            pct_start=0.3,
            cycle_momentum=False,
        )
        scaler = torch.amp.GradScaler("cuda")

        @torch.no_grad()
        def predict(x, rc: bool, chunk: int = 4096) -> np.ndarray:
            model.eval()
            o = []
            for i in range(0, len(x), chunk):
                xb = x[i : i + chunk].float()
                if rc:
                    xb = xb.flip(1).flip(2)
                o.append(model(xb).float().cpu())
            return torch.cat(o).numpy()

        t0 = time.time()
        best_all, state_all, ep_all = -2.0, None, -1
        best_pair, state_pair, ep_pair = -2.0, None, -1
        hist, stopped = [], None
        for ep in range(epochs):
            model.train()
            perm = torch.randperm(n_tr, device=dev)
            tl = []
            for b in range(steps_pe):
                ib = perm[b * bs : (b + 1) * bs]
                sh = torch.randint(-S, S + 1, (len(ib),), device=dev)
                pos = (S + sh)[:, None] + arW[None, :]
                xb = torch.gather(wide[ib], 2, pos[:, None, :].expand(-1, 4, -1)).float()
                rcm = torch.rand(len(ib), device=dev) > 0.5
                xb = torch.where(rcm[:, None, None], xb.flip(1).flip(2), xb)
                with torch.autocast("cuda", dtype=torch.float16):
                    pr = model(xb).float()
                    loss = (Fn.mse_loss(pr, y_tr[ib], reduction="none").mean(0) * lw_n).mean()
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                tl.append(loss.item())
            vp = predict(va_x, rc=False)
            rs = [pear(vp[:, j], va_y[:, j]) for j in range(a.heads)]
            m_all = float(np.mean(rs))
            m_pair = float(np.mean([rs[j] for j in pair_idx]))
            hist.append(
                {
                    "epoch": ep + 1,
                    "train_loss": float(np.mean(tl)),
                    "val_r_mean_all": m_all,
                    "val_r_mean_pair": m_pair,
                    **{f"val_r_{c}": rs[j] for j, c in enumerate(cells)},
                }
            )
            if np.isfinite(m_all) and m_all > best_all:
                best_all, ep_all = m_all, ep
                state_all = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if np.isfinite(m_pair) and m_pair > best_pair:
                best_pair, ep_pair = m_pair, ep
                state_pair = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if ep % 10 == 0 or ep == epochs - 1:
                print(
                    f"  [{name}] ep {ep + 1}/{epochs} loss {np.mean(tl):.4f} "
                    f"val all {m_all:.4f} pair {m_pair:.4f} "
                    f"({' '.join(f'{c} {r:.4f}' for c, r in zip(cells, rs))})",
                    flush=True,
                )
            if (time.time() - t0) > a.max_min * 60:
                stopped = f"time limit {a.max_min} min at epoch {ep + 1}"
                print(f"  [{name}] {stopped}", flush=True)
                break
        if state_all is None:
            (out / f"{name}_FAILED.json").write_text(
                json.dumps({"stage": "train", "reason": "no finite validation Pearson"}, indent=2)
            )
            print(f"  {name} TRAIN FAILED: no finite val r", flush=True)
            continue
        if a.heads == 2 and ep_all != ep_pair:
            raise SystemExit("2-head run: the two selection rules must pick the same epoch")
        if state_pair is None:
            # Only reachable if the pair mean was never finite while the all-head mean was;
            # fall back rather than crash, and say so in the artefact.
            state_pair, ep_pair = state_all, ep_all
            stopped = (stopped or "") + " [pair checkpoint fell back to the all-head checkpoint]"

        report: dict = {}
        preds: dict = {}
        for sel, st in (("all", state_all), ("pair", state_pair)):
            model.load_state_dict(st)
            for key, x in (("val", va_x), ("test", te_x), ("testall", ta_x)):
                f_, r_ = predict(x, rc=False), predict(x, rc=True)
                preds[f"{sel}_{key}_pred"] = ((f_ + r_) / 2).astype(np.float32)
            p = preds[f"{sel}_test_pred"]
            for j, c in enumerate(cells):
                report[f"{sel}_test_r_{c}"] = pear(p[:, j], te_y[:, j])
                report[f"{sel}_val_r_{c}"] = pear(preds[f"{sel}_val_pred"][:, j], va_y[:, j])
            report[f"{sel}_test_r_mean_pair"] = float(
                np.mean([report[f"{sel}_test_r_{c}"] for c in PAIR])
            )
            report[f"{sel}_test_r_mean_all"] = float(
                np.mean([report[f"{sel}_test_r_{c}"] for c in cells])
            )
            report[f"{sel}_test_r_delta_K562_minus_HepG2"] = pear(
                p[:, pair_idx[0]] - p[:, pair_idx[1]],
                te_y[:, pair_idx[0]] - te_y[:, pair_idx[1]],
            )
        bad = [
            k for k, v in preds.items() if not np.isfinite(v).all() or float(np.abs(v).max()) > 1e3
        ]
        if bad:
            (out / f"{name}_FAILED.json").write_text(
                json.dumps({"stage": "predict", "reason": f"exploded on {bad}"}, indent=2)
            )
            print(f"  {name} EXPLODED on {bad}", flush=True)
            continue

        meta = {
            "name": name,
            "arm": "cx182_crossover_and_head_count",
            "arch_key": arch["key"],
            "arch_kind": arch["kind"],
            "arch_meta": arch.get("meta")
            or {
                k: arch.get("entry", {}).get(k)
                for k in ("cameo_id", "cameo_name", "cameo_class", "source_sha1_12")
            },
            "build": binfo,
            "heads": a.heads,
            "cells": cells,
            "labels": "Gosai Table S2 measured log2FC (real)",
            "lfcSE_filter": (not a.no_filter),
            "n_rows_all": n_all,
            "n_rows_after_filter": n_keep,
            "D": len(idx),
            "data_seed": a.data_seed,
            "row_signature": f"{row_sig:08x}",
            "loss": {
                "kind": "plain MSE, mean over rows then weighted mean over heads",
                "head_weights": [float(x) for x in lw.tolist()],
                "normalised_weights": [float(x) for x in lw_n.tolist()],
                "note": (
                    "with equal weights the per-cell gradient share is 1/heads, so K562 and "
                    "HepG2 carry 1/2 each at 2 heads and 1/3 each at 3; no row is dropped or "
                    "duplicated between the two, only the share changes"
                ),
            },
            "selection": {
                "all": f"best epoch by mean validation r over {cells} (epoch {ep_all + 1})",
                "pair": f"best epoch by mean validation r over {list(PAIR)} (epoch {ep_pair + 1})",
                "read_off_note": (
                    "for a 3-head run, the 'pair' columns ARE the free read-off of the two "
                    "relevant outputs, selected by the same rule the 2-head run uses"
                ),
            },
            "best_epoch_all": ep_all + 1,
            "best_epoch_pair": ep_pair + 1,
            "epochs_run": len(hist),
            "epochs_requested": epochs,
            "stopped_early": stopped,
            "cfg": a.cfg,
            "hparams": {**cfg, "flank_ctx": F, "shift_max": S, "input_length": W},
            "seed": seed,
            "n_params": n_params,
            "data": a.data,
            "report": report,
            "history": hist,
            "train_time_sec": time.time() - t0,
            "gpu": gpu,
            "smoke": bool(a.smoke),
        }
        np.savez(out / f"{name}.npz", **preds)
        (out / f"{name}_meta.json").write_text(json.dumps(meta, indent=2, default=str))
        print(
            f"{name}: {n_params:,}p ep_all {ep_all + 1} ep_pair {ep_pair + 1} | test(all) "
            + " ".join(f"{c} {report[f'all_test_r_{c}']:.4f}" for c in cells)
            + f" | pair-mean {report['all_test_r_mean_pair']:.4f}"
            + f" delta {report['all_test_r_delta_K562_minus_HepG2']:.4f}"
            + f" ({(time.time() - t0) / 60:.1f} min, {gpu})",
            flush=True,
        )
    print("DONE_CX182", flush=True)


if __name__ == "__main__":
    main()
