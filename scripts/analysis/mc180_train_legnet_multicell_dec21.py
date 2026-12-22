"""Tuned MPRA-LegNet on the full Gosai training set, three cells, REAL measured labels (arm mc180).

One shared trunk with a 3-wide final layer and a plain MSE, because this project has already
measured the alternatives: two independent towers lose on the between-cell difference, and
supervising the contrast with its own head or loss term hurt every metric including r(delta)
itself (ag140). So the only thing that changes against the single-cell bank is the width of
the last Linear.

Recipe: the tuned per-size recipe from docs/TUNED_LEGNET.md. The doc tunes 10k/30k/100k and
states that 300k and above are untuned; the 300k arm that the Dec-21 three-way comparison
runs on is e300_wd05 (AdamW, peak lr 0.01, weight decay 0.05, batch 1024, 300 epochs,
one-cycle), and 639k is the next rung up with no measured recipe of its own, so e300_wd05 is
carried over and the choice is stamped into every artefact.

Input standard from albench/arch_search/harness_standard.py: 20 real plasmid bases per side
(240 bp in), training window shifted +-10 over real bases, centred at evaluation, predictions
averaged over both strands. The encoder here is a vectorised rewrite of
flank_context.wide_onehot -- a per-base Python loop over 639k x 260 does not finish -- and it
is asserted identical to wide_onehot on a sample at startup rather than trusted.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

CELLS = ("K562", "HepG2", "SKNSH")
ARCH = dict(
    in_ch=4,
    stem_ch=64,
    stem_ks=11,
    ef_ks=9,
    ef_block_sizes=[80, 96, 112, 128],
    pool_sizes=[2, 2, 2, 2],
    resize_factor=4,
)
CFGS = {
    "e300_wd05": dict(batch=1024, epochs=300, max_lr=0.01, wd=0.05),
    "e200_wd05": dict(batch=1024, epochs=200, max_lr=0.01, wd=0.05),
    "e500_wd05": dict(batch=1024, epochs=500, max_lr=0.01, wd=0.05),
}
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="/grid/wsbs/home_norepl/christen/ALBench-S2F")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--cfg", default="e300_wd05", choices=sorted(CFGS))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--tag", default=None)
    ap.add_argument(
        "--smoke", type=int, default=0, help="override the epoch count for the end-to-end check"
    )
    ap.add_argument(
        "--limit", type=int, default=0, help="smoke only: cap the number of training rows"
    )
    ap.add_argument(
        "--no_panel", action="store_true", help="skip the 18-set oracle_v3 evaluation panel"
    )
    ap.add_argument(
        "--arch",
        default="legnet",
        help="legnet | cameo:<cameo_id, e.g. arch-C260> | loop:<name>, the member to train",
    )
    ap.add_argument(
        "--cameo_pack", default="/grid/koo/home/christen/nov25_extra/bin/cameo_arch_pack.json"
    )
    ap.add_argument("--loop_meta", default="", help="meta json carrying a loop arch's `source`")
    ap.add_argument(
        "--save_weights",
        action="store_true",
        help="also write the selected state_dict; the diversity rule needs embeddings, and "
        "this project has already lost a 3-output bank by saving predictions only",
    )
    a = ap.parse_args()
    sys.path.insert(0, a.repo)

    import torch

    from albench.arch_search.flank_context import wide_onehot
    from albench.arch_search.harness_standard import FLANK_CTX, INPUT_LEN, SHIFT_MAX

    F, S = FLANK_CTX, SHIFT_MAX
    W = INPUT_LEN
    cfg = dict(CFGS[a.cfg])
    if a.smoke:
        cfg["epochs"] = a.smoke
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    name = a.tag or f"mc180_{a.cfg}_s{a.seed}"
    if (out / f"{name}_meta.json").exists():
        print(f"{name} already done", flush=True)
        return

    z = np.load(a.data, allow_pickle=True)
    cells = [str(c) for c in z["cells"]]
    if cells != list(CELLS):
        raise SystemExit(f"cell order in the data file is {cells}, expected {list(CELLS)}")
    tr_s, tr_y = z["train_seqs"], np.asarray(z["train_y"], np.float32)
    va_s, va_y = z["val_seqs"], np.asarray(z["val_y"], np.float32)
    te_s, te_y = z["test_seqs"], np.asarray(z["test_y"], np.float32)
    ta_s = z["testall_seqs"]  # every chr7/13 row, so the lfcSE filter can be scored both ways
    if a.limit:
        tr_s, tr_y = tr_s[: a.limit], tr_y[: a.limit]
    # A +100k arm appends acquired rows whose only label is the K562 oracle, so HepG2 and
    # SK-N-SH are legitimately NaN THERE and must be masked out of the loss. Everywhere else a
    # non-finite label is still a prep bug, and a row with no finite cell at all is useless.
    tr_m = np.isfinite(tr_y).astype(np.float32)
    n_masked = int((1.0 - tr_m).sum())
    if n_masked and not np.isfinite(tr_y[:, 0]).all():
        raise SystemExit("some training rows have no K562 label; every row must supervise K562")
    if n_masked:
        bad = np.nonzero((tr_m.sum(1) == 0))[0]
        if len(bad):
            raise SystemExit(f"{len(bad)} training rows have no finite label in any cell")
        print(
            f"  masked loss: {n_masked:,} of {tr_y.size:,} label cells are absent "
            f"({n_masked / tr_y.size:.2%}); they contribute nothing to the gradient",
            flush=True,
        )
    tr_y = np.nan_to_num(tr_y, nan=0.0, posinf=0.0, neginf=0.0)
    print(
        f"train {len(tr_s):,}  val {len(va_s):,}  test {len(te_s):,}  test_all_chr7_13 {len(ta_s):,}  "
        f"cfg {a.cfg} {cfg}",
        flush=True,
    )

    # The standard is the authority on the encoding; this only has to be the same thing, faster.
    probe = [str(s) for s in tr_s[:256]]
    for m in (F, F + S):
        if not np.array_equal(wide_onehot_fast(probe, m).astype(np.float32), wide_onehot(probe, m)):
            raise SystemExit(
                f"vectorised encoder disagrees with flank_context.wide_onehot at margin {m}"
            )
    print(f"  encoder matches flank_context.wide_onehot at margins {F} and {F + S}", flush=True)

    dev = torch.device("cuda")
    gpu = torch.cuda.get_device_name(0)
    wide = torch.from_numpy(wide_onehot_fast(tr_s, F + S)).to(dev)  # (N, 4, 260) uint8
    va_x = torch.from_numpy(wide_onehot_fast(va_s, F)).to(dev)
    te_x = torch.from_numpy(wide_onehot_fast(te_s, F)).to(dev)
    ta_x = torch.from_numpy(wide_onehot_fast(ta_s, F)).to(dev)
    arW = torch.arange(W, device=dev)
    # The unshifted training window must be the evaluation window, or the +-10 augmentation is
    # silently off-centre and every number is drawn from a model that never saw the eval frame.
    centred = torch.gather(wide[:8], 2, (S + arW)[None, None, :].expand(8, 4, -1))
    if not torch.equal(centred, torch.from_numpy(wide_onehot_fast(tr_s[:8], F)).to(dev)):
        raise SystemExit(
            "window layout mismatch: the centred crop of the wide tensor is not the eval encoding"
        )
    y_tr = torch.from_numpy(tr_y).to(dev)
    m_tr = torch.from_numpy(tr_m).to(dev)
    n_tr = len(tr_s)

    torch.manual_seed(a.seed)
    np.random.seed(a.seed % (2**32))
    torch.cuda.manual_seed_all(a.seed)
    # The ensemble is heterogeneous, so the architecture is an argument rather than this
    # file's name. All three kinds are built through the same validated helpers cx182 used,
    # which is what makes a member here comparable with the cx182 numbers; `legnet` is the
    # default and reproduces the single-architecture arms exactly.
    sys.path.insert(0, str(Path(a.repo) / "scripts/analysis"))
    from cx179_model_heads_dec21 import build_cameo, build_legnet, build_loop_arch

    arch_info: dict = {"arch": a.arch}
    if a.arch == "legnet":
        model, binfo = build_legnet(a.repo, 3, ARCH)
    elif a.arch.startswith("cameo:"):
        pack = json.load(open(a.cameo_pack))
        by_id = {m["cameo_id"]: m for m in pack["models"]}
        entry = by_id.get(a.arch.split(":", 1)[1])
        if entry is None:
            raise SystemExit(f"{a.arch}: not in {a.cameo_pack}; have {sorted(by_id)}")
        model, binfo = build_cameo(entry, 3, seq_len=W)
        arch_info["cameo_name"] = entry.get("cameo_name")
    elif a.arch.startswith("loop:"):
        src = json.load(open(a.loop_meta))["source"]
        model, binfo = build_loop_arch(src, 3, seq_len=W)
        if model is None:
            raise SystemExit(f"{a.arch}: {binfo.get('reason')}")
        arch_info["loop_meta"] = a.loop_meta
    else:
        raise SystemExit(f"unknown --arch {a.arch!r}")
    arch_info.update(binfo)
    model = model.to(dev)
    model.eval()
    with torch.no_grad():
        shp = tuple(model(va_x[:4].float()).shape)
    # Without this a silently un-widened model trains and scores as if the extra two cells
    # were free, which is exactly how a 1-output model would look in a 3-cell table.
    if shp != (4, 3):
        raise SystemExit(f"{a.arch} output shape {shp}, expected (4, 3)")
    print(f"  arch {a.arch}: {binfo.get('n_params'):,} parameters", flush=True)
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

    def val_rs(p):
        return [pear(p[:, j], va_y[:, j]) for j in range(3)]

    t0 = time.time()
    best, best_state, best_ep, hist = -2.0, None, -1, []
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
                # Masked mean: with an all-ones mask this is exactly Fn.mse_loss, so the
                # base arm's numbers are unchanged by the +100k machinery.
                mb = m_tr[ib]
                loss = (((model(xb).float() - y_tr[ib]) ** 2) * mb).sum() / mb.sum()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tl.append(loss.item())
        rs = val_rs(predict(va_x, rc=False))
        m = float(np.mean(rs))
        hist.append(
            {
                "epoch": ep + 1,
                "train_loss": float(np.mean(tl)),
                "val_pearson_mean": m,
                **{f"val_r_{c}": rs[j] for j, c in enumerate(CELLS)},
            }
        )
        if np.isfinite(m) and m > best:
            best, best_ep = m, ep
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if ep % 10 == 0 or ep == epochs - 1:
            print(
                f"  ep {ep + 1}/{epochs} loss {np.mean(tl):.4f} val mean r {m:.4f} "
                f"({' '.join(f'{c} {r:.4f}' for c, r in zip(CELLS, rs))}) best ep {best_ep + 1}",
                flush=True,
            )
    if best_state is None:
        raise SystemExit(f"{name}: no finite validation Pearson in any epoch")
    model.load_state_dict(best_state)

    preds = {}
    for key, x in (("val", va_x), ("test", te_x), ("testall", ta_x)):
        f, r_ = predict(x, rc=False), predict(x, rc=True)
        preds[f"{key}_pred"] = ((f + r_) / 2).astype(np.float32)
        preds[f"fwd_{key}_pred"] = f.astype(np.float32)
    bad = [k for k, v in preds.items() if not np.isfinite(v).all() or float(np.abs(v).max()) > 1e3]
    if bad:
        raise SystemExit(f"{name}: predictions exploded on {bad}")

    report = {}
    for j, c in enumerate(CELLS):
        report[f"val_r_{c}"] = pear(preds["val_pred"][:, j], va_y[:, j])
        report[f"test_r_{c}"] = pear(preds["test_pred"][:, j], te_y[:, j])
    report["val_r_mean"] = float(np.mean([report[f"val_r_{c}"] for c in CELLS]))
    report["test_r_mean"] = float(np.mean([report[f"test_r_{c}"] for c in CELLS]))
    report["test_r_delta_K562_minus_HepG2"] = pear(
        preds["test_pred"][:, 0] - preds["test_pred"][:, 1], te_y[:, 0] - te_y[:, 1]
    )
    if "test_oracle_k562" in z.files:
        report["test_r_K562_oracle_labels"] = pear(
            preds["test_pred"][:, 0], np.asarray(z["test_oracle_k562"], np.float64)
        )

    # The study's standard 18-set panel, scored here rather than afterwards because this
    # script saves predictions and not weights: a set left out now cannot be recovered
    # without retraining. The panel is K562 oracle_v3 labels, so only the K562 head is read;
    # it is the comparable column for every other student in this project. A missing panel
    # must not lose a 3-hour run, so it degrades to a warning.
    panel_r = {}
    if not a.no_panel:
        try:
            sys.path.insert(0, a.repo)
            from experiments.scaling_hp_search import load_all_test_sets

            for sname, (pseqs, plab) in sorted(load_all_test_sets().items()):
                px = torch.from_numpy(wide_onehot_fast([str(s) for s in pseqs], F)).to(dev)
                pf, pr = predict(px, rc=False), predict(px, rc=True)
                preds[f"test_pred_{sname}"] = ((pf + pr) / 2).astype(np.float32)
                preds[f"oracle_{sname}"] = np.asarray(plab, np.float32)
                panel_r[sname] = pear(preds[f"test_pred_{sname}"][:, 0], plab)
                del px
            report["panel_r_K562"] = panel_r
            print(
                "  panel: " + " ".join(f"{k} {v:.4f}" for k, v in sorted(panel_r.items())),
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001 - the panel is a bonus, the run is not
            report["panel_error"] = f"{type(exc).__name__}: {exc}"
            print(f"  PANEL SKIPPED: {report['panel_error']}", flush=True)

    meta = {
        "arm": "mc180_legnet_multicell_real",
        "cfg": a.cfg,
        "hparams": {
            "architecture": ARCH,
            "optimizer": "AdamW",
            "weight_decay": cfg["wd"],
            "max_lr": cfg["max_lr"],
            "start_lr": cfg["max_lr"] / 25,
            "schedule": "OneCycleLR pct_start 0.3, full schedule, no early stop",
            "batch_size": bs,
            "epochs": epochs,
            "loss": "mse over 3 outputs",
            "precision": "fp16 autocast + GradScaler",
            "grad_clip": 1.0,
            "flank_ctx": F,
            "shift_max": S,
            "input_length": W,
            "augmentation": f"shift uniform +-{S} on real plasmid flank (every sample), reverse complement p 0.5",
            "selection": "best epoch by MEAN validation Pearson over the 3 cells (forward only)",
            "head": "shared trunk, single 3-wide final Linear; no difference head, no contrast loss (ag140)",
        },
        "cells": list(CELLS),
        "labels": "Gosai Table S2 measured log2FC (real), 3 cells",
        "seed": a.seed,
        "n_train": n_tr,
        "n_params": n_params,
        "best_epoch": best_ep + 1,
        # epochs_requested vs epochs_reached is the truncation check: a walltime kill leaves a
        # meta file behind only if the loop finished, but a short --smoke or a changed cfg does
        # not, so both numbers are stamped and compared downstream rather than assumed equal.
        "epochs_requested": epochs,
        "epochs_reached": len(hist),
        "arch": a.arch,
        "arch_info": arch_info,
        "n_acquired_rows": int(tr_m[:, 1].size - tr_m[:, 1].sum()),
        "n_masked_label_cells": n_masked,
        "arm_provenance": json.loads(str(z["arm_provenance"]))
        if "arm_provenance" in z.files
        else None,
        "data": a.data,
        "report": report,
        "history": hist,
        "train_time_sec": time.time() - t0,
        "gpu": gpu,
        "smoke": bool(a.smoke),
        "pearson_note": "val_pred / test_pred are reverse-complement averaged; fwd_* are forward only",
    }
    np.savez(out / f"{name}.npz", **preds)
    if a.save_weights:
        torch.save(best_state, out / f"{name}.pt")
    (out / f"{name}_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    print(
        f"{name}: best ep {best_ep + 1} val mean r {report['val_r_mean']:.4f} | test "
        + " ".join(f"{c} {report[f'test_r_{c}']:.4f}" for c in CELLS)
        + f" | mean {report['test_r_mean']:.4f} delta {report['test_r_delta_K562_minus_HepG2']:.4f}"
        + f" ({(time.time() - t0) / 60:.1f} min, {gpu})",
        flush=True,
    )
    print("DONE_MC180_TRAIN", flush=True)


if __name__ == "__main__":
    main()
