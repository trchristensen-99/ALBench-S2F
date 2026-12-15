"""The two acceptance tests: is the architecture procedure unbiased, and is it reliable?

UNBIASED. Architectures discovered on each of three corpora, trained and stacked on each of
the three. The diagnostic is the HOME-FIELD ADVANTAGE, mean(diagonal) - mean(off-diagonal).
If a per-corpus search inflates its own corpus, every reservoir comparison made that way
carries that inflation, and the reservoir ranking -- which the whole study rests on -- is
partly a ranking of how well the search did on each.

Rank preservation matters more than the mean. What the study needs is that the ORDER of
corpora is the same whichever architecture set scores them; a uniform offset would be
harmless, a reordering would not.

RELIABLE. A menu built from each independent repeat of the same search, stacked on its own
corpus. The quantity is the spread of the ENSEMBLE across repeats, not of single models: a
procedure whose individual models vary but whose ensemble does not is fine for us, and the
single-model figure says nothing about that.
"""

from __future__ import annotations

import glob
import json
import os

import numpy as np

K = "/grid/koo/home/christen/nov25_extra"


def pearson(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 10 or a[m].std() == 0 or b[m].std() == 0:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


_Y = None


def val_labels(n):
    global _Y
    if _Y is None:
        from albench.paths import resolve

        _Y = np.asarray(np.load(resolve("val_v0c"), allow_pickle=True)["oracle_labels"], float)
    return _Y if len(_Y) == n else None


def ensemble(d: str, k: int = 10) -> tuple[float, int]:
    """Plain mean of the k best members by their own recorded val r."""
    js = sorted(glob.glob(f"{d}/members/*.json"))
    rows, preds = [], []
    for f in js:
        try:
            r = json.load(open(f))
        except Exception:
            continue
        vp = f.replace(".json", ".val.npy")
        if r.get("val_r") is None or not os.path.exists(vp):
            continue
        rows.append(r)
        preds.append(np.asarray(np.load(vp), float).ravel())
    if not preds:
        return float("nan"), 0
    order = np.argsort([-r["val_r"] for r in rows])
    P = np.stack([preds[i] for i in order])[: min(k, len(preds))]
    y = val_labels(P.shape[1])
    return (pearson(P.mean(0), y) if y is not None else float("nan")), len(preds)


def main() -> int:
    corp = ["genomic", "evoaug_paper2023", "hg38_random"]
    short = {c: c.split("_")[0] for c in corp}

    print("=== TRANSFER MATRIX: ensemble val r, rows = searched on, cols = trained on")
    M = np.full((3, 3), np.nan)
    for i, src in enumerate(corp):
        for j, ev in enumerate(corp):
            d = f"{K}/outputs/ac136/transfer_from-{src}_on-{ev}"
            if os.path.isdir(d):
                M[i, j], _ = ensemble(d)
    print(f"{'searched on':<16}" + "".join(f"{short[c]:>14}" for c in corp))
    for i, src in enumerate(corp):
        print(
            f"{short[src]:<16}"
            + "".join(
                f"{M[i, j]:>14.4f}" if np.isfinite(M[i, j]) else f"{'-':>14}" for j in range(3)
            )
        )

    diag = np.array([M[i, i] for i in range(3)])
    off = np.array([M[i, j] for i in range(3) for j in range(3) if i != j])
    if np.isfinite(diag).any() and np.isfinite(off).any():
        adv = np.nanmean(diag) - np.nanmean(off)
        print(
            f"\nhome-field advantage = {adv:+.4f}  "
            f"(diagonal {np.nanmean(diag):.4f}, off-diagonal {np.nanmean(off):.4f})"
        )
        print("  a positive value means a per-corpus search flatters its own corpus")

    print("\n  rank preservation -- the order of corpora under each architecture set:")
    base = None
    for i, src in enumerate(corp):
        col = M[i]
        if not np.isfinite(col).all():
            continue
        order = [short[corp[j]] for j in np.argsort(-col)]
        print(f"    searched on {short[src]:<10} -> {' > '.join(order)}")
        base = base or order
        if order != base:
            print("      (differs from the first: the ranking is NOT preserved)")

    print("\n=== RELIABILITY: the same search repeated, ensemble spread across repeats")
    print(f"{'corpus':<16}{'rep1':>10}{'rep2':>10}{'spread':>10}{'members':>10}")
    for c in corp:
        vals, n = [], 0
        for rep in (1, 2):
            d = f"{K}/outputs/ac136/reliability_{c}_rep{rep}"
            if os.path.isdir(d):
                v, n = ensemble(d)
                vals.append(v)
        if len(vals) == 2 and all(np.isfinite(vals)):
            print(
                f"{short[c]:<16}{vals[0]:>10.4f}{vals[1]:>10.4f}{abs(vals[0] - vals[1]):>10.4f}{n:>10}"
            )
    print("\n  for scale: the single-model run-to-run sd of this loop is about 0.008.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
