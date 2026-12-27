"""Prepare the floor wave, and ask the free questions before buying the expensive ones.

Three things, all CPU, all of which change what is worth a GPU:

  1. WHAT TRUNCATION ACTUALLY COST ar195. 55% of 681 models stopped on the clock, and
     corr(params, truncated) = +0.44 while corr(params, val_r) ~ 0, so "capacity does not buy
     accuracy" could be an artefact of the bigger models being the censored ones. Uncensoring
     them by retraining is NOT affordable -- one ar195 model is 9.8 h on a V100 at D=600k, so
     a 30-model sample is 300-600 GPU-h against a 150 GPU-h budget. But every meta carries its
     per-epoch validation history, and that says how fast a run was still improving when the
     clock stopped. A truncated run on a flat trajectory lost nothing; one still climbing lost
     something we can bound. Measure the bound before buying the experiment.

  2. THE y230 ARM COMPARISON HAS A DRAW-COUNT CONFOUND. P1 is the cell's BEST validation
     Pearson -- a maximum over however many models that cell trained. The arms did not train
     the same number: base 24 models over 4 cells, prixfixe 76 over 4. A maximum over 19 draws
     beats a maximum over 6 draws with no difference in the underlying distribution at all.
     Recompute P1 with the draw count matched by subsampling to the smallest cell, and report
     both.

  3. EXTRACT THE ARCHITECTURES for the floor wave, from the metas' own `source` field, so the
     wave trains the exact networks y230 produced rather than a retyped approximation.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def load(root: Path) -> list[dict]:
    rows = []
    for p in root.rglob("*_meta.json"):
        try:
            m = json.load(open(p))
        except Exception:
            continue
        if isinstance(m, dict):
            m["_path"] = str(p)
            m["_cell"] = p.parent.name
            rows.append(m)
    return rows


def hist_vals(m: dict) -> np.ndarray:
    """Per-epoch validation Pearson, whatever shape the harness wrote it in."""
    h = m.get("history")
    if h is None:
        return np.array([])
    if isinstance(h, dict):
        for k in ("val_pearson", "val_r", "val"):
            if k in h:
                return np.asarray(h[k], float)
        return np.array([])
    if isinstance(h, list) and h and isinstance(h[0], dict):
        for k in ("val_pearson", "val_r", "val"):
            if k in h[0]:
                return np.asarray([e.get(k, np.nan) for e in h], float)
    if isinstance(h, list):
        try:
            return np.asarray(h, float)
        except Exception:
            return np.array([])
    return np.array([])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--human", required=True)
    ap.add_argument("--yeast", required=True)
    ap.add_argument("--archdir", required=True, help="where to write extracted Net sources")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out: dict = {}

    print("=" * 78)
    print("1. ar195: what did the clock actually cost? (from each run's own history)")
    print("=" * 78)
    hu = load(Path(a.human))
    withh = [m for m in hu if len(hist_vals(m)) >= 10]
    print(f"{len(hu):,} metas, {len(withh):,} with a usable per-epoch history")

    rows = []
    for m in withh:
        v = hist_vals(m)
        v = v[np.isfinite(v)]
        if len(v) < 10:
            continue
        run = np.maximum.accumulate(v)
        # how much did the LAST 20% of the run still add? a censored run that was flat over
        # its final fifth was not going to gain much more; one still climbing was.
        k = max(int(0.2 * len(run)), 3)
        tail_gain = float(run[-1] - run[-1 - k])
        rows.append(
            {
                "params": int(m.get("n_params") or 0),
                "val_r": float(m.get("val_pearson") or np.nan),
                "trunc": bool(m.get("truncated_by_time")),
                "ep": int(m.get("epochs_trained") or 0),
                "req": int(m.get("epochs_requested") or 0),
                "tail_gain": tail_gain,
                "cell": m["_cell"],
                "model_id": m.get("model_id"),
                "path": m["_path"],
            }
        )
    if rows:
        P = np.array([r["params"] for r in rows], float)
        V = np.array([r["val_r"] for r in rows], float)
        T = np.array([r["trunc"] for r in rows], float)
        G = np.array([r["tail_gain"] for r in rows], float)
        ok = np.isfinite(V) & np.isfinite(G)
        print(f"\ncorr(params, truncated) = {np.corrcoef(P[ok], T[ok])[0, 1]:+.3f}")
        print(f"corr(params, val_r)     = {np.corrcoef(P[ok], V[ok])[0, 1]:+.3f}")
        print(f"corr(truncated, val_r)  = {np.corrcoef(T[ok], V[ok])[0, 1]:+.3f}")
        tr, cv = ok & (T > 0), ok & (T == 0)
        print(
            f"\nfinal-fifth gain in best-so-far val r:"
            f"\n  truncated runs (n={tr.sum()}): median {np.median(G[tr]):+.4f}  p90 {np.percentile(G[tr], 90):+.4f}"
            f"\n  converged runs (n={cv.sum()}): median {np.median(G[cv]):+.4f}  p90 {np.percentile(G[cv], 90):+.4f}"
        )
        print(
            "\nREAD THIS AS A BOUND, NOT AN ESTIMATE. The final-fifth gain is what the run was\n"
            "still earning per 20% of its length at the moment it was cut. Continuing costs at\n"
            "least as much again and earns at most about this much, because these curves are\n"
            "concave. If the truncated median is small next to the between-arm effects we care\n"
            "about, truncation is not what is producing corr(params, val_r) ~ 0."
        )
        # the same correlation, restricted to runs the clock never touched
        if cv.sum() > 20:
            print(
                f"\ncorr(params, val_r) among NEVER-TRUNCATED runs only (n={cv.sum()}): "
                f"{np.corrcoef(P[cv], V[cv])[0, 1]:+.3f}"
            )
            print(
                "  This is the censoring-free version of the capacity claim. If it matches the\n"
                "  all-runs number, the claim survives the confound without a single new GPU-hour."
            )
        # by parameter tertile
        qs = np.percentile(P[ok], [33, 67])
        print(
            f"\n{'params tertile':>16} {'n':>5} {'%trunc':>7} {'val_r p50':>10} {'tail gain p50':>14}"
        )
        for lab, sel in (
            ("low", P[ok] <= qs[0]),
            ("mid", (P[ok] > qs[0]) & (P[ok] <= qs[1])),
            ("high", P[ok] > qs[1]),
        ):
            idx = np.where(ok)[0][sel]
            print(
                f"{lab:>16} {len(idx):>5} {100 * T[idx].mean():>6.1f}% {np.median(V[idx]):>10.4f} "
                f"{np.median(G[idx]):>14.4f}"
            )
        out["ar195"] = {
            "n_with_history": len(rows),
            "corr_params_trunc": float(np.corrcoef(P[ok], T[ok])[0, 1]),
            "corr_params_valr": float(np.corrcoef(P[ok], V[ok])[0, 1]),
            "corr_params_valr_untruncated": float(np.corrcoef(P[cv], V[cv])[0, 1])
            if cv.sum() > 20
            else None,
            "tail_gain_trunc_median": float(np.median(G[tr])) if tr.sum() else None,
            "tail_gain_conv_median": float(np.median(G[cv])) if cv.sum() else None,
        }
    else:
        print("no histories on disk -- the bound cannot be taken this way")
        out["ar195"] = {"n_with_history": 0}

    print()
    print("=" * 78)
    print("2. y230: P1 is a MAXIMUM, and the arms did not draw the same number of times")
    print("=" * 78)
    ye = load(Path(a.yeast))
    cells = defaultdict(list)
    for m in ye:
        if m.get("val_pearson") is not None:
            cells[m["_cell"]].append(float(m["val_pearson"]))
    arms = defaultdict(list)
    for c, v in cells.items():
        mm = re.match(r"y230_([a-z]+)_r(\d+)", c)
        if mm:
            arms[mm.group(1)].append((c, np.array(v)))
    nmin = min(len(v) for a_ in arms.values() for _, v in a_)
    print(f"\nsmallest cell has {nmin} models; matching every cell to that by subsampling\n")
    print(
        f"{'arm':>10} {'cells':>6} {'models/cell':>12} {'P1 raw':>9} {'P1 matched':>12} {'sd matched':>11}"
    )
    rng = np.random.default_rng(42)
    res = {}
    for arm in sorted(arms):
        per = [len(v) for _, v in arms[arm]]
        raw = np.array([v.max() for _, v in arms[arm]])
        # expected max over nmin draws, averaged over many subsamples -- removes the draw-count
        # advantage without throwing away the data
        matched = np.array(
            [
                np.mean([rng.choice(v, size=nmin, replace=False).max() for _ in range(2000)])
                for _, v in arms[arm]
            ]
        )
        sd = float(matched.std(ddof=1)) if len(matched) > 1 else float("nan")
        print(
            f"{arm:>10} {len(raw):>6} {np.mean(per):>12.1f} {raw.mean():>9.4f} "
            f"{matched.mean():>12.4f} {sd:>11.4f}"
        )
        res[arm] = {
            "cells": len(raw),
            "models_per_cell": float(np.mean(per)),
            "P1_raw": float(raw.mean()),
            "P1_matched": float(matched.mean()),
            "sd_matched": sd,
        }
    pooled = float(
        np.sqrt(
            np.mean([r["sd_matched"] ** 2 for r in res.values() if np.isfinite(r["sd_matched"])])
        )
    )
    print(
        f"\npooled within-arm sd (draw-matched): {pooled:.4f}; rule needs a gap > {2 * pooled:.4f}"
    )
    base = res.get("base", {}).get("P1_matched")
    if base is not None:
        print("\narm - base, draw-count matched:")
        for arm, r in sorted(res.items()):
            if arm == "base":
                continue
            d = r["P1_matched"] - base
            print(f"  {arm:>10} {d:+.4f}   {'DIFFERENT' if abs(d) > 2 * pooled else 'null'}")
    out["y230_draw_matched"] = res
    out["y230_pooled_sd_matched"] = pooled

    print()
    print("=" * 78)
    print("3. extracting architectures for the floor wave")
    print("=" * 78)
    ad = Path(a.archdir)
    ad.mkdir(parents=True, exist_ok=True)
    ok = [
        m for m in ye if m.get("val_pearson") and m.get("source") and not m.get("truncated_by_time")
    ]
    ok.sort(key=lambda m: -float(m["val_pearson"]))
    # one per distinct idea, then spread over the parameter range so the floor is not measured
    # only on models of one size -- capacity is the axis under suspicion next door
    seen, picks = set(), []
    for m in ok:
        key = (m.get("idea") or "")[:60]
        if key in seen:
            continue
        seen.add(key)
        picks.append(m)
    picks = picks[:12]
    picks.sort(key=lambda m: int(m["n_params"]))
    chosen = (
        [picks[0], picks[len(picks) // 3], picks[2 * len(picks) // 3]] if len(picks) >= 3 else picks
    )
    man = []
    for m in chosen:
        name = f"{m['_cell']}__{m['model_id']}"
        p = ad / f"{name}.py"
        p.write_text(m["source"])
        spe = float(m["train_time_sec"]) / max(int(m["epochs_trained"]), 1)
        man.append(
            {
                "name": name,
                "path": str(p),
                "n_params": int(m["n_params"]),
                "val_pearson": float(m["val_pearson"]),
                "sec_per_epoch_h100": spe,
                "idea": m.get("idea"),
            }
        )
        print(
            f"  {name:>34}  {int(m['n_params']):>10,} params  val {float(m['val_pearson']):.4f}  {spe:.1f} s/epoch"
        )
    out["floor_archs"] = man
    Path(a.out).write_text(json.dumps(out, indent=2, default=str))
    print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
