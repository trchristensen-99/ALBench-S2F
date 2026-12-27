"""tb253 readout: the yeast noise floor, the yeast cap constants, and the paired GPU factor.

WRITTEN BEFORE THE WAVE FINISHED, like y230's. The endpoints below are what the wave is judged
on; anything computed afterwards is exploratory and has to say so.

PRE-COMMITTED ENDPOINTS

  F1 THE FLOOR. Between-seed sd of validation Pearson, per (architecture, D, GPU class). This
     is the number every yeast ranking is read against and exactly one point of it exists
     today (dream_rnn/e60: 0.0101 at 30k, 0.0012 at 100k). Reported per architecture, not
     pooled, because whether the floor depends on the architecture is the open question -- a
     pooled sd assumes the answer.

  F2 THE FLOOR ON THE ENDPOINT WE ACTUALLY BUY. Between-seed sd of the contrast endpoint
     (r2_diff x var(diff)). The library is bought for the difference between two growth
     conditions, so a floor on val_pearson does not license a claim about the contrast. y230's
     S1 arm-level spread was 0.2038 against arm means of 0.85-1.15, i.e. a fifth of the
     signal; if the seed floor is of that order, no contrast ranking is callable at all.

  F3 WHICH PANEL CLASSES ARE READABLE. Between-seed sd per eval class, against the class's own
     spread. native_genomic is the yeast extrapolation endpoint at n=578 and is expected to be
     the noisiest; this says by how much, which §3.2(a) asks for and nobody has measured.

  G1 THE PAIRED GPU FACTOR. Same architecture, same D, same seeds, both classes. Two numbers:
     the per-epoch wall ratio (the hardware factor GPU_FACTORS is supposed to hold) and the
     val-r difference between classes, which should be ~0 because these runs are uncapped --
     if it is not, the GPU class is changing the result and not just the clock.

  G2 THE YEAST CAP CONSTANTS. sec/epoch and epoch-of-best per (D, class), uncensored by
     construction. This is what time_budget.py's yeast numbers should be fitted on; §3.2(b)
     says to edit that file and nothing else.

  G3 WHAT A CAP WOULD HAVE COST, FOR FREE. These runs keep their per-epoch history, so any
     wall cap can be applied to them afterwards. Replaying y230's flat 20-minute cap against
     each run gives the truncation penalty as a function of parameter count -- the
     capacity/convergence entanglement, measured rather than argued, and without retraining
     anything. ar195 cannot be asked this: 0 of its 682 metas kept a history.

    python scratchpad/dec27/tb256_floor_readout.py <out-root>/tb253
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def gpu_class(g: str) -> str:
    g = (g or "").upper()
    return "V100" if "V100" in g else "H100" if "H100" in g or "A100" in g else "other"


def hist(m: dict) -> np.ndarray:
    h = m.get("history")
    if isinstance(h, list) and h:
        if isinstance(h[0], dict):
            for k in ("val_pearson", "val_r", "val"):
                if k in h[0]:
                    return np.asarray([e.get(k, np.nan) for e in h], float)
        else:
            try:
                return np.asarray(h, float)
            except Exception:
                pass
    return np.array([])


def sd(x) -> float:
    x = np.asarray([v for v in x if np.isfinite(v)], float)
    return float(x.std(ddof=1)) if len(x) > 1 else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--cap_min", type=float, default=20.0, help="the cap to replay in G3")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    rows = []
    for p in Path(a.root).rglob("*_meta.json"):
        if "/smoke/" in str(p):
            continue
        try:
            m = json.load(open(p))
        except Exception:
            continue
        if not isinstance(m, dict) or m.get("val_pearson") is None:
            continue
        m["_arch"] = str(m.get("arch", "?")).replace(".py", "")
        m["_gpu"] = gpu_class(str(m.get("gpu", "")))
        rows.append(m)
    print(f"{len(rows)} models under {a.root}")
    if not rows:
        return 2

    key = lambda m: (m["_arch"], int(m.get("D") or 0), m["_gpu"])  # noqa: E731
    groups = defaultdict(list)
    for m in rows:
        groups[key(m)].append(m)
    out: dict = {}

    print("\n" + "=" * 86)
    print("F1 THE FLOOR: between-seed sd of validation Pearson")
    print("=" * 86)
    print(
        f"{'architecture':>14} {'D':>9} {'gpu':>6} {'seeds':>6} {'params':>10} {'mean':>8} {'sd':>8} {'range':>8}"
    )
    f1 = {}
    for k in sorted(groups):
        g = groups[k]
        v = [float(x["val_pearson"]) for x in g]
        s = sd(v)
        print(
            f"{k[0]:>14} {k[1]:>9,} {k[2]:>6} {len(v):>6} {int(g[0].get('n_params') or 0):>10,} "
            f"{np.mean(v):>8.4f} {s:>8.4f} {max(v) - min(v):>8.4f}"
        )
        f1["|".join(map(str, k))] = {"n": len(v), "mean": float(np.mean(v)), "sd": s}
    out["F1_val_pearson"] = f1
    for D in sorted({int(m.get("D") or 0) for m in rows}):
        ss = [v["sd"] for kk, v in f1.items() if f"|{D}|" in kk and np.isfinite(v["sd"])]
        if ss:
            print(
                f"\n  pooled over architectures at D={D:,}: sd {np.sqrt(np.mean(np.square(ss))):.4f} "
                f"(min {min(ss):.4f}, max {max(ss):.4f})"
            )
    print("\n  Reference, the only yeast point that existed before this wave:")
    print("    dream_rnn/e60  sd 0.0101 at D=30k, 0.0012 at D=100k")
    print("  A spread of per-architecture sds much wider than that means the floor is not one")
    print("  number and a ranking must be read against the sd of ITS OWN architectures.")

    print("\n" + "=" * 86)
    print("F2 THE FLOOR ON THE CONTRAST ENDPOINT -- what the library is actually bought for")
    print("=" * 86)
    print(f"{'architecture':>14} {'D':>9} {'gpu':>6} {'mean':>10} {'sd':>9} {'sd/mean':>9}")
    f2 = {}
    for k in sorted(groups):
        c = [x.get("val_contrast_recovered") for x in groups[k]]
        c = [float(x) for x in c if x is not None]
        if len(c) < 2:
            continue
        s = sd(c)
        print(
            f"{k[0]:>14} {k[1]:>9,} {k[2]:>6} {np.mean(c):>10.4f} {s:>9.4f} {s / max(abs(np.mean(c)), 1e-9):>8.1%}"
        )
        f2["|".join(map(str, k))] = {"mean": float(np.mean(c)), "sd": s}
    out["F2_contrast"] = f2
    print("\n  y230 read its arms on this endpoint with a within-arm spread of 0.2038. If the")
    print("  seed sd above is of that order, that comparison was never callable.")

    print("\n" + "=" * 86)
    print("F3 WHICH EVAL CLASSES ARE READABLE")
    print("=" * 86)
    classes = sorted(
        {k[5:] for m in rows for k in (m.get("report") or {}) if k.startswith("test_")}
    )
    print(
        f"{'class':>22} "
        + " ".join(
            f"{str(D // 1000) + 'k':>9}" for D in sorted({int(m.get("D") or 0) for m in rows})
        )
    )
    f3 = {}
    for c in classes:
        line = f"{c:>22} "
        for D in sorted({int(m.get("D") or 0) for m in rows}):
            ss = []
            for k in groups:
                if k[1] != D:
                    continue
                v = [(m.get("report") or {}).get(f"test_{c}") for m in groups[k]]
                v = [float(x) for x in v if x is not None]
                if len(v) > 1:
                    ss.append(sd(v))
            line += f"{np.sqrt(np.mean(np.square(ss))):>9.4f} " if ss else f"{'-':>9} "
            if ss:
                f3[f"{c}|{D}"] = float(np.sqrt(np.mean(np.square(ss))))
        print(line)
    out["F3_panel_sd"] = f3

    print("\n" + "=" * 86)
    print("G1 THE PAIRED GPU FACTOR -- same architecture, same D, same seeds, both classes")
    print("=" * 86)
    print(
        f"{'architecture':>14} {'D':>9} {'s/ep H100':>10} {'s/ep V100':>10} {'ratio':>7} "
        f"{'val r H100':>11} {'val r V100':>11} {'delta':>8}"
    )
    g1 = {}
    for arch in sorted({m["_arch"] for m in rows}):
        for D in sorted({int(m.get("D") or 0) for m in rows}):
            h = groups.get((arch, D, "H100"), [])
            v = groups.get((arch, D, "V100"), [])
            if not h or not v:
                continue
            sh = np.median(
                [float(x["train_time_sec"]) / max(int(x.get("epochs_run") or 1), 1) for x in h]
            )
            sv = np.median(
                [float(x["train_time_sec"]) / max(int(x.get("epochs_run") or 1), 1) for x in v]
            )
            rh = float(np.mean([float(x["val_pearson"]) for x in h]))
            rv = float(np.mean([float(x["val_pearson"]) for x in v]))
            print(
                f"{arch:>14} {D:>9,} {sh:>10.2f} {sv:>10.2f} {sv / sh:>7.2f} {rh:>11.4f} {rv:>11.4f} {rv - rh:>+8.4f}"
            )
            g1[f"{arch}|{D}"] = {"ratio": float(sv / sh), "d_val_r": rv - rh}
    out["G1_gpu_factor"] = g1
    if g1:
        r = [x["ratio"] for x in g1.values()]
        d = [abs(x["d_val_r"]) for x in g1.values()]
        print(
            f"\n  paired per-epoch ratio: median {np.median(r):.2f}  (min {min(r):.2f}, max {max(r):.2f})"
        )
        print(f"  GPU_FACTORS['V100'] is 5.0; the docstring claims a measured 2.8-3.6x.")
        print(f"  |val r| difference between classes: max {max(d):.4f} -- compare with the F1 sd.")
        print("  If the ratio varies much across architectures, a single scalar factor is the")
        print("  wrong shape and the cap is biased per architecture, which is a search bias.")

    print("\n" + "=" * 86)
    print("G2 THE YEAST CAP CONSTANTS, uncensored by construction")
    print("=" * 86)
    print(
        f"{'D':>9} {'gpu':>6} {'n':>4} {'sec/ep p50':>11} {'p90':>8} {'best ep p50':>12} {'p90':>6} {'min for p90':>12}"
    )
    g2 = {}
    for D in sorted({int(m.get("D") or 0) for m in rows}):
        for gc in ("H100", "V100"):
            g = [m for m in rows if int(m.get("D") or 0) == D and m["_gpu"] == gc]
            if not g:
                continue
            spe = [float(m["train_time_sec"]) / max(int(m.get("epochs_run") or 1), 1) for m in g]
            be = [int(m.get("best_epoch") or 0) for m in g]
            need = np.percentile(spe, 90) * np.percentile(be, 90) / 60.0
            print(
                f"{D:>9,} {gc:>6} {len(g):>4} {np.percentile(spe, 50):>11.2f} {np.percentile(spe, 90):>8.2f} "
                f"{np.percentile(be, 50):>12.0f} {np.percentile(be, 90):>6.0f} {need:>12.1f}"
            )
            g2[f"{D}|{gc}"] = {
                "n": len(g),
                "sec_per_epoch_p90": float(np.percentile(spe, 90)),
                "best_epoch_p90": float(np.percentile(be, 90)),
                "minutes_for_p90": float(need),
            }
    out["G2_cap"] = g2
    print("\n  Edit albench/core/time_budget.py from this table and nothing else (AGENTS.md).")

    print("\n" + "=" * 86)
    print(f"G3 WHAT A {a.cap_min:.0f}-MINUTE CAP WOULD HAVE COST -- replayed, not retrained")
    print("=" * 86)
    print(
        f"{'architecture':>14} {'params':>10} {'D':>9} {'gpu':>6} {'epochs kept':>12} {'val r':>8} {'capped':>8} {'cost':>8}"
    )
    g3 = []
    for k in sorted(groups, key=lambda k: int(groups[k][0].get("n_params") or 0)):
        for m in groups[k]:
            h = hist(m)
            if len(h) < 2:
                continue
            spe = float(m["train_time_sec"]) / max(len(h), 1)
            keep = max(int((a.cap_min * 60) // max(spe, 1e-9)), 1)
            full = float(np.nanmax(h))
            cap = float(np.nanmax(h[:keep])) if keep < len(h) else full
            g3.append(
                {
                    "arch": k[0],
                    "params": int(m.get("n_params") or 0),
                    "D": k[1],
                    "gpu": k[2],
                    "kept": min(keep, len(h)),
                    "total": len(h),
                    "full": full,
                    "capped": cap,
                    "cost": full - cap,
                }
            )
    for k in sorted(groups, key=lambda k: int(groups[k][0].get("n_params") or 0)):
        sel = [r for r in g3 if (r["arch"], r["D"], r["gpu"]) == k]
        if not sel:
            continue
        print(
            f"{k[0]:>14} {sel[0]['params']:>10,} {k[1]:>9,} {k[2]:>6} "
            f"{np.mean([r['kept'] for r in sel]):>7.0f}/{np.mean([r['total'] for r in sel]):<4.0f} "
            f"{np.mean([r['full'] for r in sel]):>8.4f} {np.mean([r['capped'] for r in sel]):>8.4f} "
            f"{np.mean([r['cost'] for r in sel]):>8.4f}"
        )
    if g3:
        P = np.array([r["params"] for r in g3], float)
        C = np.array([r["cost"] for r in g3], float)
        if len(set(P)) > 2:
            print(f"\n  corr(params, cost of the cap) = {np.corrcoef(P, C)[0, 1]:+.3f}")
            print("  Positive means the cap penalises big models specifically, which is the")
            print("  entanglement that makes any capacity conclusion from a capped wave suspect.")
        out["G3_cap_replay"] = {
            "corr_params_cost": float(np.corrcoef(P, C)[0, 1]) if len(set(P)) > 2 else None,
            "mean_cost": float(C.mean()),
        }
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=2, default=str))
        print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
