"""Train an AlphaGenome S1 yeast oracle: frozen encoder, head only, with a settable horizon.

WHY THIS EXISTS. S1 is the warm start every S2 run builds on, and until now it had no entry
point of its own -- it was only reachable through the scaling harness, with its horizon
hardcoded at 50 epochs and patience 5. So the S1 that the whole yeast oracle chain rests on
had never been tuned, or even varied.

It also had two defects that made its nominal horizon meaningless, both now fixed in
``_train_ag_s1_student``:

  * stopping was decided by ``float(loss)`` -- the LAST BATCH of the epoch. A single batch
    swings far more than the epoch-to-epoch improvement being tested, so patience fired on
    noise and S1 halted near epoch 6 of a nominal 50.
  * the weights returned were whatever existed when patience ran out, with no restore, so
    they were not even from the epoch it claimed to select.

Because of those two, the existing S1 checkpoints are not a measurement of what a frozen
AlphaGenome encoder can do on yeast. This re-measures it properly, which matters twice over:
S1 is the honest floor for the S2 decision, and a better S1 is a better place for S2 to start.

Scored on the same held-out DREAM test set as the S2 script, against the same references
(DREAM-RNN 0.9647, the previous S1 0.6076), so the three are directly comparable.

    python experiments/train_ag_yeast_s1_oracle.py --fold-id 0 --epochs 50 --patience 10
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments"))


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 10 or a[m].std() == 0 or b[m].std() == 0:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold-id", type=int, required=True)
    ap.add_argument("--n-folds", type=int, default=10)
    ap.add_argument("--folds-npy", default="data/yeast/oracle_folds_v2.npy")
    ap.add_argument("--data-path", default="data/yeast")
    ap.add_argument("--out-dir", default="outputs/yeast_ag_s1")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument(
        "--patience",
        type=int,
        default=10,
        help="epochs without an improvement in the EPOCH-MEAN loss. The old default of 5 was "
        "applied to last-batch loss, where it stopped on noise.",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-classes", default="data/yeast/eval_classes_v2.npz")
    ap.add_argument("--max-train", type=int, default=0, help="debug: cap training rows")
    a = ap.parse_args()

    out = Path(a.out_dir) / f"fold_{a.fold_id}_s1_lr{a.lr}_ep{a.epochs}_pat{a.patience}"
    out.mkdir(parents=True, exist_ok=True)

    # Same data and split construction as the S2 script, so an S1 and an S2 number for a
    # fold are computed on identical rows and can be differenced.
    # context_mode="alphagenome384": the AG encoder reads a wider window than the DREAM-RNN's
    # 150 bp. Passing dream150 would feed it sequences shaped for a different model, a
    # mismatch that shows up only as mediocre accuracy.
    from exp1_1_scaling import _train_ag_s1_student

    from data.yeast import YeastDataset

    ds = YeastDataset(a.data_path, split="train", context_mode="alphagenome384")
    seqs = np.asarray([str(s) for s in ds.sequences])
    labels = np.asarray(ds.labels, dtype=np.float32)

    folds = np.load(a.folds_npy)
    if len(folds) != len(seqs):
        raise SystemExit(
            f"fold map has {len(folds):,} entries but the training set has {len(seqs):,}. "
            "The folds were built against a specific dataset build; they are not interchangeable."
        )
    test_fold = a.fold_id
    val_fold = (a.fold_id + 1) % a.n_folds
    tr = ~np.isin(folds, [test_fold, val_fold])
    if a.max_train:
        idx = np.flatnonzero(tr)[: a.max_train]
        tr = np.zeros_like(tr)
        tr[idx] = True
    print(f"fold {a.fold_id}: train {tr.sum():,} (held-out test fold {test_fold})", flush=True)

    t0 = time.time()
    model = _train_ag_s1_student(
        "yeast",
        list(seqs[tr]),
        labels[tr],
        a.lr,
        a.batch_size,
        a.seed,
        epochs=a.epochs,
        patience=a.patience,
    )
    train_s = time.time() - t0
    print(f"trained in {train_s / 60:.1f} min", flush=True)

    res: dict = {
        "fold_id": a.fold_id,
        "stage": "s1",
        "train_n": int(tr.sum()),
        "train_minutes": round(train_s / 60, 1),
        "lr": a.lr,
        "batch_size": a.batch_size,
        "epochs": a.epochs,
        "patience": a.patience,
        "seed": a.seed,
    }

    ev = REPO / a.eval_classes
    if ev.exists():
        z = np.load(ev, allow_pickle=True)
        es = [str(s) for s in z["sequences"]]
        ey = np.asarray(z["labels"], dtype=np.float64).ravel()
        preds = []
        for s in range(0, len(es), 2048):
            preds.append(np.asarray(model.predict(es[s : s + 2048]), np.float64).ravel())
        p = np.concatenate(preds)[: len(es)]
        r = pearson(p, ey)
        res["dream_test"] = {"n": int(len(es)), "pearson": round(r, 4)}
        print(f"\nDREAM test set: n={len(es):,} pearson={r:.4f}", flush=True)
        print("  reference: DREAM-RNN 0.9647, previous S1 0.6076", flush=True)
        # S1 is a frozen human/mouse encoder, so it is not expected to reach the RNN. What
        # matters here is whether the old 0.6076 was the encoder's ceiling or an artefact of
        # stopping on noise -- a materially higher number means the latter.
        print(
            "  vs previous S1: "
            + (
                f"+{r - 0.6076:.4f} -- the old number was a stopping artefact, not a ceiling"
                if r > 0.6076 + 0.02
                else f"{r - 0.6076:+.4f} -- within noise of the old S1; the ceiling is real"
            ),
            flush=True,
        )
        if "classes" in z.files:
            cls = np.asarray(z["classes"])
            res["dream_test"]["by_class"] = {
                str(c): round(pearson(p[cls == c], ey[cls == c]), 4)
                for c in sorted(set(cls.tolist()))
            }
    else:
        print(f"WARNING: {ev} not found; no DREAM-test number for this fold", flush=True)

    (out / "metrics.json").write_text(json.dumps(res, indent=2))
    print(f"-> {out / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
