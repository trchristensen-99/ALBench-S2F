"""Does a two-cell oracle HEAD cost per-cell accuracy, and does head structure change the delta?

Why this exists. mc170 shows, from the stored per-fold predictions, that one multi-cell ensemble
beats two single-cell ones at a fixed model budget -- but only under an assumption it cannot
test: that a model asked to emit BOTH cells is as accurate per cell as a model asked for one.
That assumption is the whole decision, and it is a head question, so this measures it directly.

Design. The AlphaGenome encoder stays fixed, which is what makes this cheap: the 856,252-row
frozen-encoder embedding cache (train_canonical.npy / train_rc.npy, (N, 5, 1536) float16) already
exists, so every head variant is an MLP fit on cached features and the encoder is never re-run.
The absolute numbers therefore sit at the Stage-1 level (frozen encoder), BELOW the deployed
Stage-2 oracle. That is fine and intended: the comparison between head structures is the point,
and all arms carry the same handicap.

The arms, which are head STRUCTURE and not loss weighting -- ag140 already closed loss weighting
by showing a between-cell delta term hurt every metric including r(delta) itself:

  separate     two independent 1-output heads, one per cell. The two-ensembles arm.
  shared       one head, final Linear emits both cells. The production arch at num_tracks=2.
  split_late   one shared trunk layer, then an independent branch per cell. The middle point.
  split_full   an independent full-depth branch per cell on the shared embedding.
  width/depth  shared at 1024-512, 512-256 and 512-512-512.

RC is handled the way the oracle handles it: a random strand at training time, and the mean of
both strands' predictions at evaluation.

Usage::

    python mc171_head_sweep.py --smoke                       # one arm, one seed, small
    python mc171_head_sweep.py --arms separate,shared,split_late,split_full --seeds 0,1
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

CACHE = Path("outputs/oracle_full856k_clean/embedding_cache")
HEPG2_LABELS = Path("outputs/oracle_v3_hepg2/cache/all_labels.npy")
POOLMAP = Path("data/k562/oracle_poolmap_v2.npy")
N_POOL = 856252
T, D = 5, 1536
FLAT = T * D


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3 or a[m].std() == 0 or b[m].std() == 0:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def mlp(din: int, widths: list[int], dout: int, p: float) -> torch.nn.Module:
    """LayerNorm is applied once on the (T, D) embedding before flattening, so it is not here.

    This reproduces models/alphagenome_heads 'boda-flatten-W1-W2': Flatten, then
    [Linear(W) -> Dropout -> ReLU] per width, then Linear(dout).
    """
    layers: list[torch.nn.Module] = []
    prev = din
    for w in widths:
        layers += [torch.nn.Linear(prev, w), torch.nn.Dropout(p), torch.nn.ReLU()]
        prev = w
    layers.append(torch.nn.Linear(prev, dout))
    return torch.nn.Sequential(*layers)


class Head(torch.nn.Module):
    """One oracle head over the frozen encoder output, in one of the structures under test."""

    def __init__(self, structure: str, widths: list[int], n_out: int, p: float = 0.1) -> None:
        super().__init__()
        self.structure = structure
        self.n_out = n_out
        self.norm = torch.nn.LayerNorm(D)
        if structure == "shared" or n_out == 1:
            self.body = mlp(FLAT, widths, n_out, p)
            self.branches = None
        elif structure == "split_late":
            # One shared trunk layer, then a per-cell branch. The cells share the first
            # non-linear read-out of the embedding and diverge after it.
            self.body = None
            self.trunk = torch.nn.Sequential(
                torch.nn.Linear(FLAT, widths[0]), torch.nn.Dropout(p), torch.nn.ReLU()
            )
            self.branches = torch.nn.ModuleList(
                [mlp(widths[0], widths[1:], 1, p) for _ in range(n_out)]
            )
        elif structure == "split_full":
            # An independent full-depth branch per cell on the shared frozen embedding:
            # everything after the encoder is private to the cell.
            self.body = None
            self.trunk = torch.nn.Identity()
            self.branches = torch.nn.ModuleList([mlp(FLAT, widths, 1, p) for _ in range(n_out)])
        else:
            raise ValueError(f"unknown head structure: {structure}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, T, D)
        z = self.norm(x).flatten(1)
        if self.branches is None:
            return self.body(z)
        h = self.trunk(z)
        return torch.cat([b(h) for b in self.branches], dim=-1)


ARMS = {
    # name:          (structure,     widths,            n_out)
    "separate": ("shared", [512, 512], 1),
    "shared": ("shared", [512, 512], 2),
    "shared_1024_512": ("shared", [1024, 512], 2),
    "shared_512_256": ("shared", [512, 256], 2),
    "shared_deep": ("shared", [512, 512, 512], 2),
    "split_late": ("split_late", [512, 512], 2),
    "split_full": ("split_full", [512, 512], 2),
}


def load_split(args) -> dict:
    folds = np.load(POOLMAP)
    if folds.shape[0] != N_POOL:
        raise SystemExit(f"{POOLMAP}: {folds.shape[0]} rows, expected {N_POOL}")
    yk = np.load(CACHE / "all_labels.npy").astype(np.float32)
    yh = np.load(HEPG2_LABELS).astype(np.float32)
    if yk.shape[0] != N_POOL or yh.shape[0] != N_POOL:
        raise SystemExit(f"label length mismatch: k562 {yk.shape}, hepg2 {yh.shape}")
    te = np.flatnonzero(folds == args.fold)
    va = np.flatnonzero(folds == (args.fold + 1) % args.n_folds)
    tr = np.flatnonzero((folds != args.fold) & (folds != (args.fold + 1) % args.n_folds))
    rng = np.random.default_rng(args.seed_split)
    if args.max_train and len(tr) > args.max_train:
        tr = np.sort(rng.choice(tr, args.max_train, replace=False))
    if args.max_eval and len(va) > args.max_eval:
        va = np.sort(rng.choice(va, args.max_eval, replace=False))
    if args.max_eval and len(te) > args.max_eval:
        te = np.sort(rng.choice(te, args.max_eval, replace=False))

    # Rows with a missing label in either cell are dropped from every arm identically, so the
    # separate and joint arms are fitted and scored on exactly the same rows.
    def keep(ix):
        return ix[np.isfinite(yk[ix]) & np.isfinite(yh[ix])]

    tr, va, te = keep(tr), keep(va), keep(te)
    print(f"split fold {args.fold}: train {len(tr):,} val {len(va):,} test {len(te):,}", flush=True)
    can = np.load(CACHE / "train_canonical.npy", mmap_mode="r")
    rc = np.load(CACHE / "train_rc.npy", mmap_mode="r")
    if can.shape != (N_POOL, T, D):
        raise SystemExit(f"cache shape {can.shape}, expected {(N_POOL, T, D)}")
    out = {}
    for nm, ix in (("tr", tr), ("va", va), ("te", te)):
        t0 = time.time()
        out[nm] = {
            "can": np.asarray(can[ix]),
            "rc": np.asarray(rc[ix]),
            "y": np.stack([yk[ix], yh[ix]], 1),
        }
        print(f"  loaded {nm}: {out[nm]['can'].shape} in {time.time() - t0:.0f}s", flush=True)
    return out


def evaluate(model, dat, dev, bs: int) -> np.ndarray:
    """RC-averaged prediction, as the oracle does it."""
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(dat["y"]), bs):
            a = torch.from_numpy(dat["can"][i : i + bs]).to(dev).float()
            b = torch.from_numpy(dat["rc"][i : i + bs]).to(dev).float()
            preds.append(((model(a) + model(b)) / 2).cpu().numpy())
    return np.concatenate(preds, 0)


def train_one(arm: str, cell: int | None, data: dict, args, seed: int, dev: str) -> dict:
    structure, widths, n_out = ARMS[arm]
    torch.manual_seed(seed)
    np.random.seed(seed % (2**32))
    model = Head(structure, widths, n_out, args.dropout).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    tr, va = data["tr"], data["va"]
    n = len(tr["y"])
    steps = -(-n // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.epochs * steps, pct_start=0.3
    )
    cols = [cell] if cell is not None else [0, 1]
    ytr = torch.from_numpy(tr["y"][:, cols])
    best, best_state, best_ep = -2.0, None, -1
    rng = np.random.default_rng(seed)
    for ep in range(args.epochs):
        model.train()
        order = rng.permutation(n)
        for i in range(0, n, args.batch):
            ix = order[i : i + args.batch]
            # RC augmentation: a random strand per sample, matching the oracle's recipe.
            pick = rng.random(len(ix)) > 0.5
            xb = np.where(pick[:, None, None], tr["can"][ix], tr["rc"][ix])
            x = torch.from_numpy(xb).to(dev).float()
            y = ytr[ix].to(dev)
            loss = torch.nn.functional.mse_loss(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        pv = evaluate(model, va, dev, args.eval_batch)
        # Model selection on the mean per-cell val r, so no arm is selected on the delta it is
        # then scored on.
        rs = [pearson(pv[:, j], va["y"][:, c]) for j, c in enumerate(cols)]
        score = float(np.mean(rs))
        if score > best:
            best, best_ep = score, ep
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        print(
            f"  {arm}/cell={cell} seed {seed} ep {ep}: val {np.round(rs, 4).tolist()}", flush=True
        )
    model.load_state_dict(best_state)
    return {"model": model, "best_val": best, "best_epoch": best_ep}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="separate,shared,split_late,split_full")
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--n-folds", type=int, default=10)
    ap.add_argument("--max-train", type=int, default=200000)
    ap.add_argument("--max-eval", type=int, default=40000)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--eval-batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-6)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--seed-split", type=int, default=42)
    ap.add_argument("--out", default="outputs/mc171_head_sweep.json")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.arms, args.seeds = "shared", "0"
        args.max_train, args.max_eval, args.epochs = 20000, 5000, 2
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device {dev}; arms {args.arms}; seeds {args.seeds}", flush=True)
    data = load_split(args)
    te = data["te"]
    rows = []
    for arm in args.arms.split(","):
        if arm not in ARMS:
            raise SystemExit(f"unknown arm {arm}; known: {sorted(ARMS)}")
        for seed in [int(s) for s in args.seeds.split(",")]:
            t0 = time.time()
            if arm == "separate":
                # Two independent single-cell heads. Different seeds per cell, because two
                # separate ensembles would never be trained as one run.
                mk = train_one(arm, 0, data, args, seed, dev)
                mh = train_one(arm, 1, data, args, seed + 1000, dev)
                pk = evaluate(mk["model"], te, dev, args.eval_batch)[:, 0]
                ph = evaluate(mh["model"], te, dev, args.eval_batch)[:, 0]
                best_val = float(np.mean([mk["best_val"], mh["best_val"]]))
                best_ep = [mk["best_epoch"], mh["best_epoch"]]
            else:
                m = train_one(arm, None, data, args, seed, dev)
                p = evaluate(m["model"], te, dev, args.eval_batch)
                pk, ph = p[:, 0], p[:, 1]
                best_val, best_ep = m["best_val"], m["best_epoch"]
            r = {
                "arm": arm,
                "seed": seed,
                "r_k562": pearson(pk, te["y"][:, 0]),
                "r_hepg2": pearson(ph, te["y"][:, 1]),
                "r_delta": pearson(pk - ph, te["y"][:, 0] - te["y"][:, 1]),
                "best_val": best_val,
                "best_epoch": best_ep,
                "n_test": int(len(te["y"])),
                "secs": round(time.time() - t0),
            }
            rows.append(r)
            print("RESULT " + json.dumps(r), flush=True)
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps({"args": vars(args), "rows": rows}, indent=1))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
