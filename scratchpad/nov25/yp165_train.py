"""Which yeast condition pair carries the most predictable contrast, and how to train for it.

Three arms, one script, because the arms must differ only in the loss and the number of heads:

    mt   one DREAM-RNN with a head per condition (and, where the data is paired, a third head
         on the difference), plain MSE on the raw targets
    st   one DREAM-RNN per condition, trained independently, differenced afterwards
    mtw  mt again with the targets standardised before the loss

The third arm exists because of a specific failure in outputs/yl151. There the contrast had a
POSITIVE Pearson r and a NEGATIVE variance explained, which is what happens when a head is
ranked correctly but scaled wrongly. The cause is arithmetic: an MSE averaged over the three
outputs is dominated by whichever output has the largest spread, and the levels have var ~18
against the difference's ~4-8. The difference head therefore supplies a small share of the
gradient, never leaves its initialisation scale, and predicts something close to a constant.
Standardising each target before the loss gives all three equal pull.

r^2 is the bound on what recalibration alone could reach, since rescaling a prediction cannot
change its correlation. Arm mtw beating that bound is the evidence that the weighting changed
what the network learned rather than merely where it sits; this is reported as
`varexp_vs_r2_bound`.

The metric that decides between the pairs is r_diff^2 * var(diff): the absolute amount of
contrast variance recovered. A normalised metric would prefer the pair whose differences are
smallest and easiest, which is the opposite of what the main study needs.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 8 or a[m].std() == 0 or b[m].std() == 0:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def build_model(width: int, n_out: int, seed: int) -> nn.Module:
    """DREAM-RNN as the repo defines it; k562 mode is the direct-regression head."""
    torch.manual_seed(seed)
    from models.dream_rnn import create_dream_rnn

    return create_dream_rnn(
        input_channels=4,
        sequence_length=width,
        task_mode="k562",
        output_dim=n_out,
    )


def onehot_gpu(codes: torch.Tensor) -> torch.Tensor:
    """(B, L) uint8 codes 0..4 -> (B, 4, L) float; code 4 (pad/N) becomes an all-zero column."""
    oh = F.one_hot(codes.long(), num_classes=5)[..., :4]
    return oh.permute(0, 2, 1).float()


def train_one(
    xtr: torch.Tensor,
    ytr: np.ndarray,
    width: int,
    seed: int,
    epochs: int,
    batch: int,
    lr: float,
    normalise: bool,
    out_weights: str,
    dev: str,
    amp: bool,
    log_every: int,
    evals: dict[str, torch.Tensor],
) -> tuple[dict[str, np.ndarray], dict]:
    """Fit one network on (B, L) codes and (B, K) targets; NaN targets are unsupervised.

    Returns raw-scale predictions for each named evaluation tensor.
    """
    n, k = ytr.shape
    obs = np.isfinite(ytr)
    mu = np.zeros(k, np.float32)
    sd = np.ones(k, np.float32)
    for j in range(k):
        v = ytr[obs[:, j], j]
        mu[j] = v.mean()
        sd[j] = v.std() if v.std() > 1e-6 else 1.0
    if normalise:
        y_fit = (ytr - mu) / sd
    else:
        y_fit = ytr.copy()
    if out_weights == "invvar":
        var = np.asarray([np.var(y_fit[obs[:, j], j]) for j in range(k)], np.float32)
        w = 1.0 / np.maximum(var, 1e-6)
        w = w / w.mean()
    else:
        w = np.ones(k, np.float32)

    y_t = torch.from_numpy(np.nan_to_num(y_fit, nan=0.0).astype(np.float32))
    m_t = torch.from_numpy(obs.astype(np.float32))
    w_t = torch.from_numpy(w).to(dev)

    net = build_model(width, k, seed).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
    per_epoch = max(1, n // batch)
    total = epochs * per_epoch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=total)
    use_amp = amp and dev == "cuda"

    g = torch.Generator().manual_seed(seed)
    t0 = time.time()
    done = 0
    hist = []
    amp_fell_back = False
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(n, generator=g)
        run, nb = 0.0, 0
        for s in range(0, n - batch + 1, batch):
            ix = perm[s : s + batch]
            xb = onehot_gpu(xtr[ix].to(dev, non_blocking=True))
            yb = y_t[ix].to(dev, non_blocking=True)
            mb = m_t[ix].to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            try:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    # output_dim == 1 makes DREAMRNN squeeze the head away; reshape so the
                    # masked loss never broadcasts (B,) against (B, 1) into a (B, B) matrix.
                    out = net(xb).float().reshape(xb.shape[0], k)
                    se = (out - yb) ** 2 * mb * w_t
                    loss = se.sum() / mb.sum().clamp(min=1.0)
            except RuntimeError as e:
                # bfloat16 is not supported by every cuDNN RNN build. Dropping to fp32 is a
                # slowdown, not a different experiment, so it is recorded and the run goes on.
                if not use_amp:
                    raise
                print(f"    autocast failed ({e}); continuing in fp32", flush=True)
                use_amp = False
                amp_fell_back = True
                out = net(xb).float().reshape(xb.shape[0], k)
                se = (out - yb) ** 2 * mb * w_t
                loss = se.sum() / mb.sum().clamp(min=1.0)
            # bfloat16 has fp32 dynamic range, so there is nothing for a GradScaler to do.
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            if done < total - 1:
                sched.step()
                done += 1
            run += float(loss.detach())
            nb += 1
        if log_every and (ep % log_every == 0 or ep == epochs - 1):
            print(
                f"    epoch {ep:>3}  train_loss={run / max(nb, 1):.4f} "
                f"({(time.time() - t0) / 60:.1f} min)",
                flush=True,
            )
        hist.append(run / max(nb, 1))

    net.eval()
    preds: dict[str, np.ndarray] = {}
    with torch.no_grad():
        for name, xe in evals.items():
            chunks = []
            for i in range(0, len(xe), 2048):
                xb = onehot_gpu(xe[i : i + 2048].to(dev))
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    chunks.append(net(xb).float().reshape(xb.shape[0], k).cpu())
            p = torch.cat(chunks).numpy().reshape(len(xe), k)
            preds[name] = p * sd + mu if normalise else p
    info = {
        "minutes": (time.time() - t0) / 60,
        "amp_fell_back_to_fp32": amp_fell_back,
        "target_mean": mu.tolist(),
        "target_sd": sd.tolist(),
        "out_weights": w.tolist(),
        "final_train_loss": hist[-1],
        "first_train_loss": hist[0],
    }
    return preds, info


def contrast_metrics(pa, pb, pd_, ta, tb) -> dict:
    """Per-condition and contrast numbers for one evaluation set.

    `pd_` is the model's own difference prediction, which is a separate head in the paired
    multi-task arm and pa - pb everywhere else; both are reported where both exist, because a
    trained difference head and a subtracted pair of heads are not the same estimator.
    """
    td = ta - tb
    out = {"n": int(len(ta))}
    for tag, p, t in (("a", pa, ta), ("b", pb, tb), ("diff", pd_, td)):
        if p is None:
            continue
        r = pearson(p, t)
        mse = float(np.mean((np.asarray(p, np.float64) - t) ** 2))
        var = float(np.var(t))
        out[f"r_{tag}"] = r
        out[f"mse_{tag}"] = mse
        out[f"var_{tag}"] = var
        out[f"varexp_{tag}"] = 1.0 - mse / var if var > 0 else float("nan")
        out[f"r2var_{tag}"] = (r * r * var) if np.isfinite(r) else float("nan")
    if "r_diff" in out and np.isfinite(out["r_diff"]):
        # r^2 is the ceiling a pure rescaling of the prediction could reach, so the gap
        # between it and the realised variance explained is the miscalibration, and beating
        # it is impossible by recalibration alone.
        out["r2_bound_diff"] = out["r_diff"] ** 2
        out["varexp_vs_r2_bound"] = out["varexp_diff"] - out["r_diff"] ** 2
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument(
        "--pair",
        required=True,
        choices=["deboer", "vaishnav", "vpair"],
        help="deboer and vpair read a paired npz; vaishnav reads the disjoint-training npz",
    )
    ap.add_argument("--arm", required=True, choices=["mt", "st", "mtw"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--n-train", type=int, default=0, help="0 = everything in the npz")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--log-every", type=int, default=5)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    z = np.load(a.data)
    width = int(z["width"])
    amp = not a.no_amp
    cfg = {
        "pair": a.pair,
        "arm": a.arm,
        "seed": a.seed,
        "epochs": a.epochs,
        "batch": a.batch,
        "lr": a.lr,
        "amp": amp,
        "width": width,
        "arch": "dream_rnn",
        "data": a.data,
        "device": dev,
    }
    print(f"yp165 {a.pair}/{a.arm} seed={a.seed} dev={dev}", flush=True)

    res: dict = {"config": cfg, "sets": {}}

    if a.pair in ("deboer", "vpair"):
        xtr = torch.from_numpy(z["train_seq"])
        atr, btr = z["train_a"], z["train_b"]
        if a.n_train and a.n_train < len(xtr):
            xtr, atr, btr = xtr[: a.n_train], atr[: a.n_train], btr[: a.n_train]
        xte = torch.from_numpy(z["test_seq"])
        tea, teb = z["test_a"].astype(np.float64), z["test_b"].astype(np.float64)
        cfg["n_train"] = int(len(xtr))
        evals = {"test": xte}
        # The paired Vaishnav npz also carries the two published evaluation intersections, so
        # the same model is scored on random held-out pairs AND on native promoters, which
        # are a different distribution from the random training sequence.
        extra = {
            k: v
            for k, v in (("native_shared", "nat"), ("random_shared", "rnd"))
            if (v + "_seq") in z.files
        }
        for label, key in extra.items():
            evals[key] = torch.from_numpy(z[key + "_seq"])
        print(f"  train {len(xtr):,} | test {len(xte):,} | extra {list(extra)}", flush=True)

        truth = {"test": (tea, teb, "test")}
        for label, key in extra.items():
            truth[label] = (z[key + "_a"].astype(np.float64), z[key + "_b"].astype(np.float64), key)

        if a.arm in ("mt", "mtw"):
            ytr = np.stack([atr, btr, atr - btr], 1).astype(np.float32)
            preds, info = train_one(
                xtr,
                ytr,
                width,
                a.seed,
                a.epochs,
                a.batch,
                a.lr,
                normalise=(a.arm == "mtw"),
                out_weights="equal",
                dev=dev,
                amp=amp,
                log_every=a.log_every,
                evals=evals,
            )
            res["train_info"] = info
            for label, (ta, tb, key) in truth.items():
                p = preds[key]
                m = contrast_metrics(p[:, 0], p[:, 1], p[:, 2], ta, tb)
                # Subtracting the two level heads is the arm-2 estimator computed inside arm
                # 1, so head-versus-subtraction is answered here without another run.
                sub = contrast_metrics(None, None, p[:, 0] - p[:, 1], ta, tb)
                m["r_diff_subtracted"] = sub.get("r_diff")
                m["varexp_diff_subtracted"] = sub.get("varexp_diff")
                m["r2var_diff_subtracted"] = sub.get("r2var_diff")
                res["sets"][label] = m
        else:
            parts: dict[str, dict[str, np.ndarray]] = {}
            for tag, y in (("a", atr), ("b", btr)):
                print(f"  --- single-task {tag} ---", flush=True)
                pr, inf = train_one(
                    xtr,
                    y.reshape(-1, 1).astype(np.float32),
                    width,
                    a.seed + (0 if tag == "a" else 1000),
                    a.epochs,
                    a.batch,
                    a.lr,
                    normalise=False,
                    out_weights="equal",
                    dev=dev,
                    amp=amp,
                    log_every=a.log_every,
                    evals=evals,
                )
                parts[tag] = pr
                res[f"train_info_{tag}"] = inf
            for label, (ta, tb, key) in truth.items():
                pa = parts["a"][key][:, 0]
                pb = parts["b"][key][:, 0]
                res["sets"][label] = contrast_metrics(pa, pb, pa - pb, ta, tb)
    else:
        xa, ya = torch.from_numpy(z["a_train_seq"]), z["a_train_y"]
        xb, yb = torch.from_numpy(z["b_train_seq"]), z["b_train_y"]
        if a.n_train:
            xa, ya, xb, yb = xa[: a.n_train], ya[: a.n_train], xb[: a.n_train], yb[: a.n_train]
        cfg["n_train_per_condition"] = int(len(xa))
        evals = {
            "nat": torch.from_numpy(z["nat_seq"]),
            "rnd": torch.from_numpy(z["rnd_seq"]),
            "a_test": torch.from_numpy(z["a_test_seq"]),
            "b_test": torch.from_numpy(z["b_test_seq"]),
        }
        truth = {
            "native_shared": (z["nat_a"].astype(np.float64), z["nat_b"].astype(np.float64), "nat"),
            "random_shared": (z["rnd_a"].astype(np.float64), z["rnd_b"].astype(np.float64), "rnd"),
        }
        print(
            f"  train/condition {len(xa):,}/{len(xb):,} | native {len(z['nat_seq']):,} "
            f"| random {len(z['rnd_seq']):,}",
            flush=True,
        )

        if a.arm in ("mt", "mtw"):
            # No sequence carries both labels, so the two heads are supervised on disjoint
            # rows and the loss is masked. The difference is then a subtraction of heads that
            # at least share a trunk, which is the only sense in which this pair can be
            # multi-task at all.
            nall = len(xa) + len(xb)
            xall = torch.cat([xa, xb])
            yall = np.full((nall, 2), np.nan, np.float32)
            yall[: len(xa), 0] = ya
            yall[len(xa) :, 1] = yb
            preds, info = train_one(
                xall,
                yall,
                width,
                a.seed,
                a.epochs,
                a.batch,
                a.lr,
                normalise=(a.arm == "mtw"),
                out_weights="equal",
                dev=dev,
                amp=amp,
                log_every=a.log_every,
                evals=evals,
            )
            res["train_info"] = info
            get = lambda name, col: preds[name][:, col]  # noqa: E731
        else:
            pa, ia = train_one(
                xa,
                ya.reshape(-1, 1).astype(np.float32),
                width,
                a.seed,
                a.epochs,
                a.batch,
                a.lr,
                normalise=False,
                out_weights="equal",
                dev=dev,
                amp=amp,
                log_every=a.log_every,
                evals=evals,
            )
            print("  --- single-task defined ---", flush=True)
            pb, ib = train_one(
                xb,
                yb.reshape(-1, 1).astype(np.float32),
                width,
                a.seed + 1000,
                a.epochs,
                a.batch,
                a.lr,
                normalise=False,
                out_weights="equal",
                dev=dev,
                amp=amp,
                log_every=a.log_every,
                evals=evals,
            )
            res["train_info_a"], res["train_info_b"] = ia, ib
            store = {"a": pa, "b": pb}
            get = lambda name, col: store["a" if col == 0 else "b"][name][:, 0]  # noqa: E731

        for label, (ta, tb, key) in truth.items():
            res["sets"][label] = contrast_metrics(
                get(key, 0), get(key, 1), get(key, 0) - get(key, 1), ta, tb
            )
        # In-distribution per-condition accuracy, on rows from the training files that were
        # never trained on. There is no contrast here: no sequence has both labels.
        res["sets"]["a_heldout"] = {
            "n": int(len(z["a_test_y"])),
            "r_a": pearson(get("a_test", 0), z["a_test_y"]),
            "mse_a": float(np.mean((get("a_test", 0) - z["a_test_y"].astype(np.float64)) ** 2)),
            "var_a": float(np.var(z["a_test_y"])),
        }
        res["sets"]["b_heldout"] = {
            "n": int(len(z["b_test_y"])),
            "r_b": pearson(get("b_test", 1), z["b_test_y"]),
            "mse_b": float(np.mean((get("b_test", 1) - z["b_test_y"].astype(np.float64)) ** 2)),
            "var_b": float(np.var(z["b_test_y"])),
        }

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    for name, m in res["sets"].items():
        bits = " ".join(
            f"{k}={v:.4f}"
            for k, v in m.items()
            if isinstance(v, float)
            and not math.isnan(v)
            and k.startswith(("r_", "r2var", "varexp"))
        )
        print(f"  [{name}] n={m.get('n')} {bits}", flush=True)
    print(f"-> {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
