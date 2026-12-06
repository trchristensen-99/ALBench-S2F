"""MPRA-LegNet with two heads: K562 and HepG2 from one trunk.

The library will be measured in both cell lines, so the student should predict both. The
evidence says the cell channel is worth about +0.52 on the designed endpoint while its
CONTENT is worth nothing -- a deliberately wrong cell description scores the same as a
right one, and both match a bare one-hot -- so the channel is really just "which head",
and two heads on a shared trunk is the honest form of it.

WHAT IS AND IS NOT CHANGED FROM THE SINGLE-HEAD TRAINER. The trunk, the tuned per-size
recipe, the 240-bp input standard with 20 real plasmid flank bases a side, the +-10 shift
and the reverse-complement averaging are all identical, because a two-head number that is
not comparable with the single-head ones answers nothing. The only change is the final
Linear, which emits two values instead of one, and the loss, which is the mean of the two
per-cell MSEs.

MODEL SELECTION IS ON THE MEAN OF THE TWO PEARSONS, not on K562. Selecting on one cell
would quietly make the other a by-product, and the whole point is that both are ordered.

FOUR NUMBERS ARE REPORTED, NOT ONE:
    r_k562, r_hepg2   per-cell, the obvious ones
    r_delta           Pearson on (K562 - HepG2), which is what a two-cell library is FOR
                      and what a model cannot get by predicting a shared mean well
    r_mean            the average of the two, as a single general-purpose summary
The delta is the one to watch. A model can score well in both cells by learning what they
share and still be useless for specificity, and only the delta separates those.

    python scratchpad/nov25/bench33_dual.py --D 30000 --cfg e500_wd2 \
        --pool <multicell.npz> --seeds 0=123 --out-root <dir>
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

R = Path(os.environ.get("ALBENCH_REPO", Path(__file__).resolve().parents[2]))
EVAL_DIR = Path(os.environ.get("ALBENCH_EVAL_MULTICELL", ""))
FLANK, SHIFT, INSERT = 20, 10, 200
WIDE = INSERT + 2 * (FLANK + SHIFT)  # the window the shift is taken from


def load_legnet():
    spec = importlib.util.spec_from_file_location(
        "human_legnet_model", R / "external/human_legnet/model.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def pearson(a, b) -> float:
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3 or a[ok].std() == 0 or b[ok].std() == 0:
        return float("nan")
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def dual_labels(z) -> np.ndarray:
    """(N, 2) float32 of [K562, HepG2], from a multicell npz.

    Accepts either the labeller's own column names or a nested pool that has been given a
    `hepg2_label` sidecar column; refuses anything else rather than guessing which column
    is which cell, because silently swapping the heads would invert every delta.
    """
    k = "k562_label" if "k562_label" in z.files else "oracle_labels"
    if k not in z.files or "hepg2_label" not in z.files:
        raise SystemExit(f"need a K562 column ({k}) and hepg2_label; this file has {list(z.files)}")
    y = np.stack([np.asarray(z[k], np.float32), np.asarray(z["hepg2_label"], np.float32)], axis=1)
    if not np.isfinite(y).all():
        raise SystemExit("non-finite labels in the training pool")
    return y


def wide_onehot(seqs: list[str], flanks) -> np.ndarray:
    """(N, 4, WIDE) with the real plasmid context either side of each 200-bp insert.

    Vectorised over the whole block. The per-character Python loop this replaces was the
    same mistake already made once in the motif scanner, and here it was worse: it runs
    over every eval set at the end of every seed, so roughly 300,000 sequences x 240 bases
    of pure-Python work per trained model. It is also what let a --smoke run saturate
    forty-five cores for eleven minutes on a login node.
    """
    up, dn = flanks
    pad = FLANK + SHIFT
    left, right = up[-pad:], dn[:pad]
    buf = "".join(left + s[:INSERT].ljust(INSERT, "N") + right for s in seqs)
    arr = np.frombuffer(buf.encode("ascii", "replace"), dtype=np.uint8).reshape(len(seqs), -1)
    arr = arr[:, :WIDE]
    out = np.zeros((len(seqs), 4, WIDE), np.float32)
    for i, c in enumerate(b"ACGT"):
        out[:, i, :] = arr == c
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--D", type=int, required=True)
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--pool", required=True, help="multicell npz with both label columns")
    ap.add_argument("--seeds", required=True, help="idx=seed[,idx=seed...]")
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--save-weights", action="store_true")
    ap.add_argument(
        "--target",
        default="both",
        choices=["both", "k562", "hepg2"],
        help="both = one trunk with two heads; a cell name = a single-head student for "
        "that cell only, which is the SEPARATE arm the joint design is compared against",
    )
    ap.add_argument(
        "--heads-mode",
        default="shared",
        choices=["shared", "split", "plus_diff"],
        help="shared = one head, final Linear emits both cells; split = an independent "
        "copy of the whole head per cell; plus_diff = shared head with a third output "
        "trained directly on K562 - HepG2",
    )
    ap.add_argument(
        "--hepg2-weight",
        type=float,
        default=1.0,
        help="weight on the HepG2 term relative to K562 in the loss",
    )
    ap.add_argument(
        "--snv-pairs", default="", help="npz with ref/alt sequences and measured deltas"
    )
    ap.add_argument(
        "--snv-weight",
        type=float,
        default=0.0,
        help="weight on the paired-delta auxiliary loss (0 disables it)",
    )
    ap.add_argument(
        "--snv-cell-weight",
        type=float,
        default=0.0,
        help="weight on the BETWEEN-CELL part of the paired delta, inside the aux term",
    )
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    import sys

    sys.path.insert(0, str(R / "scripts/program_oct22"))
    import bench33_common as C
    from bench33_legnet import ARCH, CFGS

    cfg = CFGS[a.cfg]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mod = load_legnet()

    COL = {"k562": 0, "hepg2": 1}
    z = np.load(a.pool, allow_pickle=True)
    tr_s = [str(s) for s in z["sequences"]][: a.D]
    tr_y = dual_labels(z)[: a.D]
    # A single-head student keeps the (N, 1) shape so the loss, the predict path and the
    # reporting below stay one code path -- the separate arm must differ from the joint one
    # ONLY in how many cells one trunk serves, or the comparison measures two things.
    if a.target != "both":
        tr_y = tr_y[:, [COL[a.target]]]
    if len(tr_s) != a.D:
        raise SystemExit(f"{a.pool} holds {len(tr_s):,} rows, --D asked for {a.D:,}")

    # Located by pattern, not by name. The labeller names its output after the input
    # file's stem, which is `val_V0`, not the asset key `val_v0c` -- and a hard-coded
    # `val_v0c.multicell.npz` failed all eighteen dual-head arms on that alone.
    vcands = sorted(EVAL_DIR.glob("*val*.multicell.npz"))
    if not vcands:
        raise SystemExit(f"no validation multicell file in {EVAL_DIR}; run mc94 first")
    if len(vcands) > 1:
        raise SystemExit(f"several validation candidates in {EVAL_DIR}: {[p.name for p in vcands]}")
    vz = np.load(vcands[0], allow_pickle=True)
    va_s = [str(s) for s in vz["sequences"]]
    va_y = dual_labels(vz)
    if a.target != "both":
        va_y = va_y[:, [COL[a.target]]]
    if set(tr_s) & set(va_s):
        raise SystemExit("the training pool overlaps the validation set")

    if a.smoke:
        tr_s, tr_y, va_s, va_y = tr_s[:512], tr_y[:512], va_s[:512], va_y[:512]
    # A smoke run must be small end to end. Truncating only train and validation left the
    # eval battery at full size -- roughly 300,000 forward passes -- so a "512-row" smoke
    # test saturated forty-five cores for eleven minutes on a login node. The eval cap
    # below is what makes --smoke mean what it says.
    smoke_cap = 256 if a.smoke else None

    if dev == "cpu":
        # A CPU fallback should never take the whole machine. torch defaults to every core,
        # which is how an accidental CPU run becomes an excessive-CPU warning for everyone
        # else on the node.
        torch.set_num_threads(min(8, os.cpu_count() or 8))

    # The plasmid sequences themselves, not C.mpra_flanks, which returns one-hot (n, 4) and
    # would need decoding back to a string only to be re-encoded here. This is the same
    # source mpra_flanks reads, so the context is identical to the single-head trainer's.
    from data.k562_full import MPRA_DOWNSTREAM, MPRA_UPSTREAM

    pad = FLANK + SHIFT
    if len(MPRA_UPSTREAM) < pad or len(MPRA_DOWNSTREAM) < pad:
        raise SystemExit(f"plasmid context shorter than the {pad} bases each side we splice")
    fl = (MPRA_UPSTREAM, MPRA_DOWNSTREAM)

    wide = torch.tensor(wide_onehot(tr_s, fl), device=dev)
    y_tr = torch.tensor(tr_y, device=dev)
    va_x = torch.tensor(wide_onehot(va_s, fl), device=dev)
    arW = torch.arange(INSERT + 2 * FLANK, device=dev)
    n_tr = len(tr_s)

    @torch.no_grad()
    def predict(model, x, bs=2048) -> np.ndarray:
        """(N, 2), reverse-complement averaged, centred window -- the eval standard."""
        model.eval()
        out = []
        pos = (SHIFT + torch.zeros(1, dtype=torch.long, device=dev))[:, None] + arW[None, :]
        for i in range(0, len(x), bs):
            xb = torch.gather(
                x[i : i + bs], 2, pos.expand(len(x[i : i + bs]), -1)[:, None, :].expand(-1, 4, -1)
            )
            p = (model(xb).float() + model(xb.flip(1).flip(2)).float()) / 2
            # LegNet squeezes its last dimension, so a one-output student returns (B,)
            # while a two-output one returns (B, 2). Everything downstream indexes columns,
            # so the shape is normalised here rather than special-cased in four places.
            out.append(p.reshape(len(xb), -1).cpu())
        return torch.cat(out).numpy()

    out_dir = Path(a.out_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [(int(k), int(v)) for k, v in (p.split("=") for p in a.seeds.split(","))]

    for idx, seed in todo:
        name = f"r{idx:02d}_dual_000"
        if (out_dir / f"{name}_meta.json").exists():
            print(f"already done: {name}", flush=True)
            continue
        t0 = time.time()
        torch.manual_seed(seed)
        np.random.seed(seed % (2**32))
        torch.cuda.manual_seed_all(seed)
        model = mod.LegNet(**ARCH).to(dev)
        model.apply(mod.initialize_weights)
        # The ONLY architectural change: two outputs instead of one. Everything upstream is
        # the published trunk, so these numbers sit on the same axes as the single-head ones.
        last = model.head[-1]
        n_out = 2 if a.target == "both" else 1
        if a.target != "both" or a.heads_mode == "shared":
            model.head[-1] = torch.nn.Linear(last.in_features, n_out).to(dev)
        elif a.heads_mode == "plus_diff":
            # A third output trained directly on the difference. The delta is what a
            # two-cell library is for, and asking the trunk to emit it is not the same as
            # subtracting two outputs that were each fitted to a cell.
            model.head[-1] = torch.nn.Linear(last.in_features, 3).to(dev)
        else:  # split: an independent copy of the whole head per cell
            import copy

            model.head = _SplitHead(model.head, last.in_features).to(dev)

        bs, epochs = cfg["batch"], cfg["epochs"]
        steps = -(-n_tr // bs)
        opt = torch.optim.AdamW(
            model.parameters(), lr=cfg["max_lr"] / 25, weight_decay=cfg.get("wd", 0.1)
        )
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt,
            max_lr=cfg["max_lr"],
            three_phase=False,
            total_steps=epochs * steps,
            pct_start=0.3,
            cycle_momentum=False,
        )
        # Paired variant data for the auxiliary loss. Loaded once, outside the epoch loop.
        # The pairs must be disjoint from the SNV eval set or the endpoint measures itself;
        # that exclusion is enforced where the file is BUILT, and the file records it.
        pair_ref = pair_alt = pair_delta = None
        if a.snv_pairs and a.snv_weight > 0:
            pz = np.load(a.snv_pairs, allow_pickle=True)
            if not bool(pz.get("test_excluded", False)):
                raise SystemExit(
                    f"{a.snv_pairs} is not marked test_excluded; training on pairs that are "
                    "also in the SNV eval set would make that endpoint measure itself"
                )
            pair_ref = torch.from_numpy(wide_onehot([str(x) for x in pz["ref"]], fl))
            pair_alt = torch.from_numpy(wide_onehot([str(x) for x in pz["alt"]], fl))
            pair_delta = torch.tensor(np.asarray(pz["delta"], np.float32))
            if pair_delta.ndim == 1:
                pair_delta = pair_delta[:, None]
            print(
                f"  aux paired-delta loss: {len(pair_ref):,} pairs, {pair_delta.shape[1]} cell(s), "
                f"weight={a.snv_weight} cell_weight={a.snv_cell_weight}",
                flush=True,
            )

        scaler = torch.amp.GradScaler("cuda")
        best, best_state, best_ep, hist = -2.0, None, -1, []
        for ep in range(epochs):
            model.train()
            perm = torch.randperm(n_tr, device=dev)
            tl = []
            for b in range(steps):
                ib = perm[b * bs : (b + 1) * bs]
                sh = torch.randint(-SHIFT, SHIFT + 1, (len(ib),), device=dev)
                pos = (SHIFT + sh)[:, None] + arW[None, :]
                xb = torch.gather(wide[ib], 2, pos[:, None, :].expand(-1, 4, -1))
                rcm = torch.rand(len(ib), device=dev) > 0.5
                xb = torch.where(rcm[:, None, None], xb.flip(1).flip(2), xb)
                with torch.autocast("cuda", dtype=torch.float16):
                    # Reshape BEFORE branching. LegNet squeezes its last dimension, so a
                    # one-output student returns (B,) and `out.shape[-1]` then reads the
                    # BATCH SIZE rather than the number of outputs -- which sent every
                    # single-cell run down the one-column branch and then broadcast (B,)
                    # against (B, 1) into a (B, B) matrix of all pairwise differences.
                    # The arms trained on that scored 0.33 where they should score 0.90.
                    out = model(xb).float().reshape(len(xb), -1)
                    yb = y_tr[ib]
                    if out.shape[-1] == 3:
                        # Columns 0,1 are the cells; column 2 is the difference, supervised
                        # against the true delta rather than read off the other two.
                        tgt = torch.cat([yb, (yb[:, :1] - yb[:, 1:2])], dim=1)
                        w = torch.tensor([1.0, a.hepg2_weight, 1.0], device=dev)
                    elif out.shape[-1] == 2:
                        tgt, w = yb, torch.tensor([1.0, a.hepg2_weight], device=dev)
                    else:
                        tgt, w = yb, torch.tensor([1.0], device=dev)
                    loss = (w * (out - tgt) ** 2).mean()
                    # AUXILIARY PAIRED-DELTA LOSS.
                    #
                    # A student can have excellent per-sequence r and still predict variant
                    # effects badly, because the effect is a small difference between two
                    # large predictions and the errors do not cancel. Supervising the
                    # difference directly is the same move that worked for the cell-type
                    # delta -- plus_diff lifted r(delta) on all 12 corpora at no per-cell
                    # cost -- applied to a second kind of difference.
                    #
                    # Two terms, both optional:
                    #   snv       f(alt) - f(ref) against the measured effect, per cell
                    #   snv_cell  how much that effect DIFFERS between the cells, i.e.
                    #             (dK) - (dH), which is the variant analogue of the
                    #             cell-type contrast and is what a ct-specific library
                    #             actually needs predicted
                    if pair_ref is not None and a.snv_weight > 0:
                        pj = torch.randint(0, len(pair_ref), (min(256, len(pair_ref)),))
                        pr = model(pair_ref[pj].to(dev)).float().reshape(len(pj), -1)
                        pa_ = model(pair_alt[pj].to(dev)).float().reshape(len(pj), -1)
                        d_pred = pa_ - pr
                        d_true = pair_delta[pj].to(dev)
                        n_cell = min(d_pred.shape[-1], d_true.shape[-1])
                        laux = ((d_pred[:, :n_cell] - d_true[:, :n_cell]) ** 2).mean()
                        if n_cell >= 2 and a.snv_cell_weight > 0:
                            laux = (
                                laux
                                + a.snv_cell_weight
                                * ((d_pred[:, 0] - d_pred[:, 1]) - (d_true[:, 0] - d_true[:, 1]))
                                .pow(2)
                                .mean()
                            )
                        loss = loss + a.snv_weight * laux
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                tl.append(loss.item())
            p = predict(model, va_x)
            # Over whatever heads this student has: both cells for a joint model, the one
            # cell for a separate one. A hard-coded p[:, 1] crashes a single-head run, and
            # selecting on K562 alone would make HepG2 a by-product of a model tuned for
            # the other cell. Column 2 of plus_diff is excluded: the difference head is
            # scored, not selected on, so all three modes are selected the same way.
            per = [pearson(p[:, j], va_y[:, j]) for j in range(va_y.shape[1])]
            rk = per[0]
            rh = per[1] if len(per) > 1 else float("nan")
            rm = float(np.mean(per))
            hist.append(
                {
                    "epoch": ep + 1,
                    "train_loss": float(np.mean(tl)),
                    "val_r_k562": rk,
                    "val_r_hepg2": rh,
                    "val_r_mean": rm,
                }
            )
            if np.isfinite(rm) and rm > best:
                best, best_ep = rm, ep
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            elif cfg.get("patience") and ep - best_ep >= cfg["patience"]:
                break
        if best_state is None:
            raise RuntimeError(f"{name}: no finite validation Pearson")
        model.load_state_dict(best_state)

        preds, report = {}, {}
        pv = predict(model, va_x)
        preds["val_pred"] = pv
        report["val"] = _four(pv, va_y, a.target)
        for f in sorted(EVAL_DIR.glob("*_oracle.multicell.npz")):
            ez = np.load(f, allow_pickle=True)
            try:
                ey = dual_labels(ez)
            except SystemExit:
                continue
            if a.target != "both":
                ey = ey[:, [COL[a.target]]]
            es = [str(s) for s in ez["sequences"]]
            if smoke_cap:
                es, ey = es[:smoke_cap], ey[:smoke_cap]
            ep_ = predict(model, torch.tensor(wide_onehot(es, fl), device=dev))
            preds[f"pred_{f.name.split('_oracle')[0]}"] = ep_
            report[f.name.split("_oracle")[0]] = _four(ep_, ey, a.target)

        meta = {
            "name": name,
            "D": a.D,
            "cfg": a.cfg,
            "pool": a.pool,
            "seed": seed,
            "heads": ["k562", "hepg2"] if a.target == "both" else [a.target],
            "loss": "mean of per-cell mse",
            "selected_on": "mean of the two validation Pearsons",
            "best_epoch": best_ep + 1,
            "best_val_r_mean": best,
            "train_time_sec": time.time() - t0,
            "report": report,
            "history": hist[-5:],
        }
        C.atomic_savez(out_dir / f"{name}.npz", **preds)
        C.atomic_write_text(out_dir / f"{name}_meta.json", json.dumps(meta, indent=1))
        if a.save_weights:
            torch.save(best_state, out_dir / f"{name}.pt")
        v = report["val"]
        shown = " ".join(f"{k} {v[k]:.4f}" for k in sorted(v) if v[k] == v[k])
        print(
            f"{name} [{a.target}/{a.heads_mode}]: val {shown} "
            f"({time.time() - t0:.0f}s, best epoch {best_ep + 1})",
            flush=True,
        )
    return 0


class _SplitHead(torch.nn.Module):
    """An independent copy of the whole head per cell, on the shared trunk output.

    `shared` lets the two cells differ only in a final linear read-out of one common
    representation. This gives each cell its own non-linear read-out while the trunk stays
    shared -- the middle point between one model and two. Whether that extra freedom buys
    anything on the DELTA is the question it exists to answer.
    """

    def __init__(self, base, in_features: int) -> None:
        super().__init__()
        import copy

        self.k = copy.deepcopy(base)
        self.h = copy.deepcopy(base)
        self.k[-1] = torch.nn.Linear(in_features, 1)
        self.h[-1] = torch.nn.Linear(in_features, 1)

    def forward(self, x):
        return torch.cat([self.k(x), self.h(x)], dim=-1)


def _four(pred: np.ndarray, true: np.ndarray, target: str = "both") -> dict:
    """The reported numbers.

    For a joint student that is the two cells, their difference and their mean. For a
    single-head student it is only the cell it was trained on: a delta needs two heads,
    and manufacturing one from a single output would be a number with no model behind it.
    """
    if target != "both" or pred.shape[1] == 1:
        r = pearson(pred[:, 0], true[:, 0])
        return {f"r_{target}": r, "r_mean": r}
    out = {
        "r_k562": pearson(pred[:, 0], true[:, 0]),
        "r_hepg2": pearson(pred[:, 1], true[:, 1]),
        # The axis a two-cell library exists for. A shared trunk can score well in both
        # cells by learning only what they share; this is what reveals that.
        "r_delta": pearson(pred[:, 0] - pred[:, 1], true[:, 0] - true[:, 1]),
        "r_mean": float(
            np.mean([pearson(pred[:, 0], true[:, 0]), pearson(pred[:, 1], true[:, 1])])
        ),
    }
    if pred.shape[1] > 2:
        # plus_diff emits the difference directly. Both are reported, because whether
        # predicting the delta beats subtracting two cell predictions is exactly what
        # that head exists to test, and quoting one would hide the answer.
        out["r_delta_head"] = pearson(pred[:, 2], true[:, 0] - true[:, 1])
    return out


if __name__ == "__main__":
    raise SystemExit(main())
