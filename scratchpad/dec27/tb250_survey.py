"""What the stored metas can and cannot tell us about the time budget and the yeast floor.

Two questions, one pass over the artefacts, because both are answered by the same fields and
neither should cost a GPU to ask:

  Q1 (time budget, AGENTS.md / YEAST_HANDOFF.md 3.2b). ``albench/core/time_budget.py`` scales
     the per-model cap by ``GPU_FACTORS`` -- V100 5.0 against a measured 2.8-3.6 -- and the
     constants were fitted on human K562 metas. Two things are worth knowing BEFORE buying a
     measurement: whether the stored metas contain any (architecture, D) that ran on BOTH GPU
     classes, i.e. whether the 2.8-3.6 range is a paired number or a mix-of-architectures
     number; and what one yeast epoch actually costs, since the yeast constants are pure
     extrapolation.

  Q2 (yeast noise floor, YEAST_HANDOFF.md 3.2d). y230 has 18 replicate cells in 5 arms. The
     readout's denominator is the within-arm ACROSS-CELL sd. This prints it per endpoint, so
     the five-arm comparison can be called readable or not readable on evidence rather than
     on the claim that "no floor exists". It also names the architectures a seed-replicate
     wave should use, with their source, parameter count and measured cost.

Run under sbatch. Writes a JSON next to its log so the launcher that follows can read the
architectures and the costs out of a file instead of out of this log.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def gpu_class(g: str) -> str:
    g = (g or "").upper()
    if "V100" in g:
        return "V100"
    if "MIG" in g or "1G." in g or "2G." in g:
        return "MIG"
    if "H100" in g or "H200" in g or "A100" in g:
        return "H100"
    return "other"


def load(roots: list[Path]) -> list[dict]:
    rows = []
    for root in roots:
        for p in root.rglob("*_meta.json"):
            try:
                m = json.load(open(p))
            except Exception:
                continue
            if not isinstance(m, dict) or m.get("epochs_trained") is None:
                continue
            m["_path"] = str(p)
            m["_cell"] = p.parent.name
            rows.append(m)
    return rows


def q(a, p):
    return float(np.percentile(a, p)) if len(a) else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--yeast", required=True, help="y230 output root")
    ap.add_argument("--human", default=None, help="ar195 output root (optional)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    out: dict = {}

    print("=" * 78)
    print("A. YEAST: what one epoch costs, and on what hardware (y230)")
    print("=" * 78)
    ye = load([Path(a.yeast)])
    print(f"{len(ye):,} yeast model metas")
    by = defaultdict(list)
    for m in ye:
        D = int(m.get("D") or m.get("n_train") or 30000)
        spe = float(m["train_time_sec"]) / max(int(m["epochs_trained"]), 1)
        by[(D, gpu_class(str(m.get("gpu", "?"))))].append((spe, m))
    print(
        f"\n{'D':>9} {'gpu':>6} {'n':>5} {'sec/epoch p50':>14} {'p90':>8} {'epochs p50':>11} {'p90':>6}"
    )
    cost = {}
    for k in sorted(by):
        spes = [x[0] for x in by[k]]
        eps = [int(x[1]["epochs_trained"]) for x in by[k]]
        print(
            f"{k[0]:>9,} {k[1]:>6} {len(spes):>5} {q(spes, 50):>14.2f} {q(spes, 90):>8.2f} "
            f"{q(eps, 50):>11.0f} {q(eps, 90):>6.0f}"
        )
        cost[f"{k[0]}|{k[1]}"] = {
            "n": len(spes),
            "sec_per_epoch_p50": q(spes, 50),
            "sec_per_epoch_p90": q(spes, 90),
            "epochs_p50": q(eps, 50),
            "epochs_p90": q(eps, 90),
        }
    out["yeast_cost"] = cost

    trunc = [bool(m.get("truncated_by_time")) for m in ye]
    print(f"\ntruncated_by_time: {sum(trunc)}/{len(trunc)} = {100 * np.mean(trunc):.1f}%")
    out["yeast_truncated_frac"] = float(np.mean(trunc)) if trunc else None

    # what a 600k rung would cost, from the measured 30k per-epoch cost
    k30 = cost.get("30000|H100")
    if k30:
        for D in (100_000, 600_000):
            scale = D / 30_000
            mins = k30["sec_per_epoch_p50"] * scale * k30["epochs_p90"] / 60.0
            print(
                f"  projected D={D:,} on H100: {k30['sec_per_epoch_p50'] * scale:.0f} s/epoch, "
                f"p90 run = {mins:.0f} min  (V100 at 3.3x = {mins * 3.3:.0f} min)"
            )
            out[f"yeast_projected_{D}"] = {"h100_min_p90": mins, "v100_min_p90": mins * 3.3}

    print()
    print("=" * 78)
    print("B. YEAST: the y230 denominator -- within-arm sd ACROSS replicate cells")
    print("=" * 78)
    # cell-best validation Pearson (P1) and cell-max contrast (S1), per arm
    cells: dict[str, dict] = defaultdict(lambda: {"vr": [], "ct": [], "pr": []})
    for m in ye:
        c = cells[m["_cell"]]
        if m.get("val_pearson") is not None:
            c["vr"].append(float(m["val_pearson"]))
        if m.get("val_contrast_recovered") is not None:
            c["ct"].append(float(m["val_contrast_recovered"]))
        if m.get("n_params"):
            c["pr"].append(int(m["n_params"]))
    arms = defaultdict(list)
    for cell, c in cells.items():
        mm = re.match(r"y230_([a-z]+)_r(\d+)", cell)
        if not mm or not c["vr"]:
            continue
        arms[mm.group(1)].append(
            {
                "cell": cell,
                "n": len(c["vr"]),
                "best_vr": max(c["vr"]),
                "best_ct": max(c["ct"] or [float("nan")]),
            }
        )
    print(
        f"\n{'arm':>10} {'cells':>6} {'models':>7} {'P1 mean':>9} {'P1 sd':>8} {'S1 mean':>9} {'S1 sd':>8}"
    )
    pooled_vr, pooled_ct, arm_sum = [], [], {}
    for arm in sorted(arms):
        v = np.array([x["best_vr"] for x in arms[arm]])
        t = np.array([x["best_ct"] for x in arms[arm]])
        nm = sum(x["n"] for x in arms[arm])
        sv = float(v.std(ddof=1)) if len(v) > 1 else float("nan")
        st = float(t.std(ddof=1)) if len(t) > 1 else float("nan")
        print(
            f"{arm:>10} {len(v):>6} {nm:>7} {v.mean():>9.4f} {sv:>8.4f} {np.nanmean(t):>9.4f} {st:>8.4f}"
        )
        if len(v) > 1:
            pooled_vr.append(sv)
            pooled_ct.append(st)
        arm_sum[arm] = {
            "cells": len(v),
            "models": nm,
            "P1_mean": float(v.mean()),
            "P1_sd": sv,
            "S1_mean": float(np.nanmean(t)),
            "S1_sd": st,
        }
    pv = float(np.sqrt(np.mean(np.square(pooled_vr)))) if pooled_vr else float("nan")
    pc = float(np.sqrt(np.mean(np.square(pooled_ct)))) if pooled_ct else float("nan")
    print(f"\npooled within-arm across-cell sd:  P1 {pv:.4f}   S1 {pc:.4f}")
    print(f"decision rule needs a gap > 2x that: P1 {2 * pv:.4f}   S1 {2 * pc:.4f}")
    base = arm_sum.get("base", {}).get("P1_mean")
    if base is not None:
        print("\narm - base on P1 (cell-best val r):")
        for arm, s in sorted(arm_sum.items()):
            if arm == "base":
                continue
            d = s["P1_mean"] - base
            print(
                f"  {arm:>10} {d:+.4f}   {'DIFFERENT' if abs(d) > 2 * pv else 'null'} (needs |d| > {2 * pv:.4f})"
            )
    out["y230_arms"] = arm_sum
    out["y230_pooled_within_arm_sd"] = {"P1": pv, "S1": pc}

    print()
    print("=" * 78)
    print("C. YEAST: architectures a seed-replicate wave should use")
    print("=" * 78)
    # distinct, well-performing, cheap: one per idea, spanning parameter count
    ok = [m for m in ye if m.get("val_pearson") and not m.get("truncated_by_time")]
    ok.sort(key=lambda m: -float(m["val_pearson"]))
    seen, picks = set(), []
    for m in ok:
        key = (m.get("idea") or m["model_id"])[:60]
        if key in seen:
            continue
        seen.add(key)
        picks.append(m)
        if len(picks) >= 8:
            break
    print(f"\n{'val_r':>7} {'params':>10} {'s/ep':>6} {'ep':>4} {'cell':>20} {'model':>14}  idea")
    cand = []
    for m in picks:
        spe = float(m["train_time_sec"]) / max(int(m["epochs_trained"]), 1)
        print(
            f"{float(m['val_pearson']):>7.4f} {int(m['n_params']):>10,} {spe:>6.1f} "
            f"{int(m['epochs_trained']):>4} {m['_cell']:>20} {m['model_id']:>14}  {(m.get('idea') or '')[:48]}"
        )
        cand.append(
            {
                "cell": m["_cell"],
                "model_id": m["model_id"],
                "meta_path": m["_path"],
                "val_pearson": float(m["val_pearson"]),
                "n_params": int(m["n_params"]),
                "sec_per_epoch": spe,
                "epochs_trained": int(m["epochs_trained"]),
                "idea": m.get("idea"),
                "train_config": m.get("train_config"),
            }
        )
    out["yeast_candidates"] = cand

    if a.human:
        print()
        print("=" * 78)
        print("D. HUMAN: is the 2.8-3.6x GPU ratio PAIRED, or a mix of architectures?")
        print("=" * 78)
        hu = load([Path(a.human)])
        print(f"{len(hu):,} human model metas")
        # an (idea, D) that ran on both classes would be a paired observation
        pair = defaultdict(set)
        for m in hu:
            D = int(m.get("D") or 0)
            pair[((m.get("idea") or m.get("model_id") or "")[:60], D)].add(
                gpu_class(str(m.get("gpu", "?")))
            )
        both = [k for k, v in pair.items() if len({"H100", "V100"} & v) == 2]
        print(
            f"(architecture, D) combinations seen on BOTH H100 and V100: {len(both)} of {len(pair)}"
        )
        out["human_paired_arch_D"] = len(both)
        out["human_total_arch_D"] = len(pair)
        byg = defaultdict(list)
        for m in hu:
            D = int(m.get("D") or 0)
            spe = float(m["train_time_sec"]) / max(int(m["epochs_trained"]), 1)
            byg[(D, gpu_class(str(m.get("gpu", "?"))))].append((spe, int(m.get("n_params") or 0)))
        print(f"\n{'D':>9} {'gpu':>6} {'n':>5} {'sec/epoch p50':>14} {'params p50':>12}")
        for k in sorted(byg):
            spes = [x[0] for x in byg[k]]
            prm = [x[1] for x in byg[k]]
            print(f"{k[0]:>9,} {k[1]:>6} {len(spes):>5} {q(spes, 50):>14.2f} {q(prm, 50):>12,.0f}")
        print(
            "\nNOTE: a ratio taken between two of these rows is only a hardware ratio if the\n"
            "parameter distributions match. Where they do not, the number is a mix effect and\n"
            "the paired measurement is the only way to separate them."
        )
        tr = [bool(m.get("truncated_by_time")) for m in hu]
        print(f"\nhuman truncated_by_time: {sum(tr)}/{len(tr)} = {100 * np.mean(tr):.1f}%")
        out["human_truncated_frac"] = float(np.mean(tr)) if tr else None

    Path(a.out).write_text(json.dumps(out, indent=2, default=str))
    print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
