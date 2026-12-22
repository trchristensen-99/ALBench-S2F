#!/usr/bin/env python
"""Read out the SK-N-SH oracle: fold table, OOF r against the ceiling, cross-cell signal (ox191).

Every number here is OUT-OF-FOLD under one routing -- each pool row scored by the single
fold model whose test fold it sits in -- for all three cells. That uniformity is the whole
point: an in-sample ensemble mean and an out-of-fold prediction differ by enough (r=0.9813,
mean |diff| 0.18 when it last happened here) that a mixed column makes the cross-cell
comparison a comparison of routings.

Each correlation is printed beside the assay's own reliability ceiling for that cell and row
set, because an oracle r of 0.90 means something very different against a ceiling of 0.91
than against one of 0.97, and SK-N-SH is the noisiest of the three cells.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

CELLS = ("K562", "HepG2", "SKNSH")
N_REF, N_ALT, N_OOD = 798_064, 35_226, 22_962
POOL = N_REF + N_ALT + N_OOD
N_FOLDS = 10
S2 = {
    "k562": REPO / "outputs" / "oracle_v3" / "s2",
    "hepg2": REPO / "outputs" / "oracle_v3_hepg2" / "s2",
    "sknsh": REPO / "outputs" / "oracle_v3_sknsh" / "s2",
}


def _r(a, b) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 2:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def _ceiling(y, se) -> tuple[float, int]:
    m = np.isfinite(y) & np.isfinite(se)
    rel = 1.0 - float(np.mean(se[m] ** 2)) / float(np.var(y[m]))
    return float(np.sqrt(max(rel, 0.0))), int(m.sum())


def fold_table(cell: str) -> list[dict]:
    rows = []
    for k in range(N_FOLDS):
        p = S2[cell] / f"fold_{k}" / "test_metrics.json"
        if not p.exists():
            continue
        m = json.loads(p.read_text())
        tm = m.get("test_metrics") or {}
        rows.append(
            {
                "fold": k,
                "test_fold": k,
                "val_fold": m.get("val_fold"),
                "n_train": m.get("n_train"),
                "n_val": m.get("n_val"),
                "n_test": m.get("n_test"),
                "best_epoch": m.get("best_epoch"),
                "best_val_pearson": m.get("best_val_pearson"),
                "test_pearson": tm.get("pearson"),
                "test_spearman": tm.get("spearman"),
                "test_mse": tm.get("mse"),
            }
        )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=REPO / "outputs/oracle_v3_sknsh/cache")
    ap.add_argument("--oof-dir", type=Path, default=REPO / "outputs/oracle_v3_sknsh/oof")
    ap.add_argument("--table", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=REPO / "outputs/oracle_v3_sknsh/REPORT.json")
    args = ap.parse_args()

    import pandas as pd

    rep: dict = {}

    # ── real labels, pool-aligned ─────────────────────────────────────────────
    cols = [*[f"{c}_log2FC" for c in CELLS], *[f"{c}_lfcSE" for c in CELLS]]
    t = pd.read_csv(args.table, sep="\t", low_memory=False, usecols=cols)
    y_ref = {c: t[f"{c}_log2FC"].to_numpy(np.float64) for c in CELLS}
    se_ref = {c: t[f"{c}_lfcSE"].to_numpy(np.float64) for c in CELLS}

    src = np.load(args.cache / "pool_source.npy")
    train_map = np.load(args.cache / "poolmap_sknsh_train.npy")
    y_sknsh = np.load(args.cache / "all_labels.npy").astype(np.float64)
    se_sknsh = np.load(args.cache / "sknsh_lfcSE.npy").astype(np.float64)
    kept = train_map >= 0

    # ── fold tables ───────────────────────────────────────────────────────────
    rep["fold_table"] = {}
    for cell in S2:
        rows = fold_table(cell)
        rep["fold_table"][cell] = rows
        if rows:
            ps = [r["test_pearson"] for r in rows if r["test_pearson"] is not None]
            print(
                f"[folds] {cell:<6} {len(rows)}/10 complete  "
                f"mean held-out test r = {np.mean(ps):.4f} (sd {np.std(ps):.4f})",
                flush=True,
            )
            for r in rows:
                print(
                    f"    fold {r['fold']}: test={r['test_fold']} val={r['val_fold']} "
                    f"n_train={r['n_train']:,} n_test={r['n_test']:,} "
                    f"best_epoch={(r['best_epoch'] or 0) + 1} "
                    f"val_r={r['best_val_pearson']:.4f} test_r={r['test_pearson']:.4f}",
                    flush=True,
                )

    # ── OOF predictions ───────────────────────────────────────────────────────
    oof = {}
    for cell in S2:
        p = args.oof_dir / f"oof_{cell}_pool.npz"
        if p.exists():
            oof[cell] = np.load(p)["pred"].astype(np.float64)
            print(f"[oof] {cell}: {len(oof[cell]):,} rows loaded", flush=True)
        else:
            print(f"[oof] {cell}: MISSING ({p})", flush=True)

    # Row sets the numbers are reported on. "designed" is carried only so the
    # out-of-scope claim is a measurement rather than an assertion.
    sets = {
        "ref_filtered": (src == 0) & kept,
        "ref_all": src == 0,
        "ref_dropped": (src == 0) & ~kept,
        "snv_alt": src == 1,
        "designed": src == 2,
        "pool_all": np.ones(POOL, dtype=bool),
    }

    # ── SK-N-SH OOF vs real, beside the ceiling ───────────────────────────────
    rep["oof_vs_real"] = {}
    for cell, col in (("sknsh", "SKNSH"), ("k562", "K562"), ("hepg2", "HepG2")):
        if cell not in oof:
            continue
        # The pool-aligned truth: SK-N-SH comes from the cache, the other two from the
        # table for the ref rows (the only rows all three cells share a source for).
        truth = np.full(POOL, np.nan)
        if cell == "sknsh":
            truth = y_sknsh.copy()
        else:
            truth[:N_REF] = y_ref[col]
        se = np.full(POOL, np.nan)
        se[:N_REF] = se_ref[col]
        if cell == "sknsh":
            se = se_sknsh.copy()
        rep["oof_vs_real"][cell] = {}
        for name, m in sets.items():
            if name in ("snv_alt", "designed", "pool_all") and cell != "sknsh":
                continue  # no pool-aligned truth for the other two outside the ref rows
            mm = m & np.isfinite(truth) & np.isfinite(oof[cell])
            if mm.sum() < 2:
                continue
            ceil, nc = _ceiling(truth[mm], se[mm])
            r = _r(truth[mm], oof[cell][mm])
            # ref_dropped is the rows the lfcSE filter removed, so its measured variance is
            # mostly replicate noise and the ceiling collapses to 0. That is the finding, not
            # an error: report the correlation and leave the ratio undefined.
            frac = r / ceil if ceil > 0 else None
            rep["oof_vs_real"][cell][name] = {
                "n": int(mm.sum()),
                "oof_r": r,
                "ceiling_r": ceil,
                "fraction_of_ceiling": frac,
            }
            print(
                f"[oof r] {cell:<6} {name:<13} n={int(mm.sum()):>7,}  r={r:.4f}  "
                f"ceiling={ceil:.4f}  "
                + (f"({frac:.3f} of ceiling)" if frac is not None else "(ceiling <= 0)"),
                flush=True,
            )

    # ── cross-cell: real vs oracle ────────────────────────────────────────────
    rep["cross_cell"] = {}
    for a, b in (("K562", "SKNSH"), ("HepG2", "SKNSH"), ("K562", "HepG2")):
        ca, cb = a.lower(), b.lower()
        for name in ("ref_filtered", "ref_all"):
            m = sets[name]
            ya = np.full(POOL, np.nan)
            ya[:N_REF] = y_ref[a]
            yb = np.full(POOL, np.nan)
            yb[:N_REF] = y_ref[b]
            real = _r(ya[m], yb[m])
            pred = _r(oof[ca][m], oof[cb][m]) if ca in oof and cb in oof else float("nan")
            rep["cross_cell"][f"{a}~{b}|{name}"] = {
                "n": int((m & np.isfinite(ya) & np.isfinite(yb)).sum()),
                "real_r": real,
                "oracle_r": pred,
            }
            print(
                f"[cross] {a}~{b:<6} {name:<13} real r={real:.4f}   oracle r={pred:.4f}",
                flush=True,
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rep, indent=2, default=float))
    print(f"\n[done] {args.out}", flush=True)


if __name__ == "__main__":
    main()
