"""Pull every finished arm into one table, for the figures and for the meeting.

Each block answers one of the outstanding questions, and each prints the yardstick the
number has to clear rather than the number alone.
"""

from __future__ import annotations

import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

K = "/grid/koo/home/christen/nov25_extra"
sys.path.insert(0, f"{K}/bin")


def metas(d: str) -> list[dict]:
    out = []
    for m in glob.glob(f"{d}/**/*_meta.json", recursive=True):
        try:
            out.append(json.load(open(m)))
        except Exception:
            pass
    return out


def rep(rows: list[dict], key: str, sub: str | None = None) -> float:
    """Mean of one endpoint across members, across the two report conventions in use.

    bench33_legnet writes flat floats under test_<name>; bench33_dual writes a dict per
    endpoint holding r_k562, r_hepg2, r_delta and r_mean. Reading only one convention is
    what returned NaN for every cell of two grids.
    """
    v = []
    for r in rows:
        src = r.get("report") or {}
        x = src.get(key)
        if x is None:
            x = src.get(f"test_{key}", r.get(key))
        if isinstance(x, dict):
            x = x.get(sub or "r_mean")
        if isinstance(x, (int, float)) and np.isfinite(x):
            v.append(float(x))
    return float(np.mean(v)) if v else float("nan")


def block_ag140() -> dict:
    """Does a between-cell delta loss buy anything, and does it need plus_diff?"""
    print("=== ag140: the between-cell delta loss (snv-weight fixed at 1)")
    print(
        f"{'cell weight':>12}{'heads':>12}{'val r':>9}{'r(delta)':>10}{'genomic':>9}{'g.delta':>9}{'n':>4}"
    )
    out = {}
    for mode in ("plus_diff", "shared"):
        for cw in ("0", "0.5", "1", "2"):
            d = f"{K}/outputs/ag140/cw{cw}_{mode}"
            rows = metas(d)
            if not rows:
                continue
            out[(mode, cw)] = {
                "val": rep(rows, "val", "r_mean"),
                "val_delta": rep(rows, "val", "r_delta"),
                "genomic": rep(rows, "genomic", "r_mean"),
                "genomic_delta": rep(rows, "genomic", "r_delta"),
            }
            o = out[(mode, cw)]
            print(
                f"{cw:>12}{mode:>12}{o['val']:>9.4f}{o['val_delta']:>10.4f}"
                f"{o['genomic']:>9.4f}{o['genomic_delta']:>9.4f}{len(rows):>4}"
            )
    base = out.get(("plus_diff", "0"))
    if base:
        print("\n  effect of the cell-delta term, against cell weight 0 in the same head mode:")
        for mode in ("plus_diff", "shared"):
            b = out.get((mode, "0"))
            if not b:
                continue
            for cw in ("0.5", "1", "2"):
                r = out.get((mode, cw))
                if r:
                    print(
                        f"    {mode:<10} cw={cw:<4} val {r['val'] - b['val']:+.4f}  "
                        f"r(delta) {r['val_delta'] - b['val_delta']:+.4f}  "
                        f"genomic {r['genomic'] - b['genomic']:+.4f}"
                    )
    return out


def block_cm137() -> dict:
    """Composition at the main run's scale, three independent pools."""
    print("\n=== cm137: composition at a 300k seed (D=450k), 3 pools")
    comps = [
        "random",
        "motif_shared_core",
        "motif_ct_enriched",
        "evoaug_paper2023",
        "mutagenesis",
        "zoonomia_orthologs",
        "union6",
        "as10m",
    ]
    out = {}
    print(f"{'composition':<22}{'genomic':>9}{'ood':>9}{'random32k':>11}{'sd(ood)':>9}{'reps':>6}")
    for c in comps:
        per = []
        for r_ in (1, 2, 3):
            d = f"{K}/outputs/cm137/{c}_300000_epistemic_rep{r_}"
            rows = metas(d)
            if rows:
                per.append({k: rep(rows, k) for k in ("genomic", "ood", "random_32k")})
        if not per:
            continue
        m = {k: float(np.mean([p[k] for p in per])) for k in per[0]}
        sd = float(np.std([p["ood"] for p in per], ddof=1)) if len(per) > 1 else float("nan")
        out[c] = dict(m, sd_ood=sd, reps=len(per))
        print(
            f"{c:<22}{m['genomic']:>9.4f}{m['ood']:>9.4f}{m['random_32k']:>11.4f}"
            + (f"{sd:>9.4f}" if np.isfinite(sd) else f"{'-':>9}")
            + f"{len(per):>6}"
        )
    return out


def block_reliability() -> dict:
    """The acceptance test that did not pass, now with more repeats."""
    print("\n=== reliability: the same search repeated, ensemble spread")
    from read_ac136 import ensemble  # the stacking used by the acceptance test

    out = {}
    for c in ("genomic", "evoaug_paper2023", "hg38_random"):
        vals = []
        for rep_ in (1, 2, 3, 4):
            d = f"{K}/outputs/ac136/reliability_{c}_rep{rep_}"
            if os.path.isdir(d):
                v, _ = ensemble(d)
                if np.isfinite(v):
                    vals.append(v)
        if vals:
            out[c] = vals
            spread = max(vals) - min(vals) if len(vals) > 1 else float("nan")
            sd = float(np.std(vals, ddof=1)) if len(vals) > 2 else float("nan")
            print(
                f"  {c:<20} {[round(v, 4) for v in vals]}  spread {spread:.4f}"
                + (f"  sd {sd:.4f}" if np.isfinite(sd) else "")
            )
    print(
        "  the bar: a 0.01 difference between corpora is only measurable if this is well under it."
    )
    return out


if __name__ == "__main__":
    res = {
        "ag140": {f"{m}|{c}": v for (m, c), v in block_ag140().items()},
        "cm137": block_cm137(),
        "reliability": block_reliability(),
    }
    Path(f"{K}/outputs/meeting_results.json").write_text(json.dumps(res, indent=1, default=float))
    print(f"\n-> {K}/outputs/meeting_results.json")
