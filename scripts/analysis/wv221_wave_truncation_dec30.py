"""Did raising the per-model time cap actually stop the clock from picking the architecture?

WHY THIS EXISTS. In the ar195 wave 56.7% of 765 models stopped on `time_cap`, and
`corr(log10 params, truncated) = +0.506`: the big models were the censored ones, so capacity
and convergence were confounded and "capacity does not buy accuracy" could not be separated
from "capacity does not get to finish". Waves w310/w320/w330 raise the per-model cap (60 min
to 1200 min, against 20-170 before). The claim that this fixed the confound is only worth
anything if it is read off `stop_reason` with denominators, so this walks every cell and
reports, per cell and per wave:

  * the `stop_reason` histogram, `unknown` counted as a value and not as an absence
    (albench/core/run_status.py: `None` is not `False`, and the hand-rolled predecessor filed
    a run guillotined at the full cap as "stopped by patience");
  * epochs trained against epochs REQUESTED, which is the thing a cap truncates;
  * `corr(log10 n_params, truncated)`, the ar195 confound statistic, recomputed identically.

WHY IT ALSO REPORTS DISPERSION. On the two-condition endpoint a model can rank the
difference correctly and still predict it far too flat -- the yl151 failure. That is not
visible in `r_diff` and it is the gap the PI's 3-student reference exposes (pred var(diff)
0.305 against a target 0.311). It is recoverable from the stamped `val_contrast` alone, with
no npz and no GPU: with slope b = r * sd_true/sd_pred, the predicted spread is
sd_pred/sd_true = r/b, so pred var(diff) = (r/b)^2 * var_diff. A ratio near 1 is calibrated;
well under 1 is a head that hedges toward the mean and will under-call every real contrast.

Usage:  python wv221_wave_truncation_dec30.py OUTDIR_GLOB [...] --out OUT.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

# Anything else is a reader bug or a writer that did not call stop_fields().
KNOWN_STOPS = ("completed", "early_stop", "time_cap", "asked_to_stop", "paused", "unknown")


def pearson(x: list[float], y: list[float]) -> float:
    a, b = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3 or a[m].std() == 0 or b[m].std() == 0:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def summarise(vals: list[float]) -> dict[str, float]:
    a = np.asarray([v for v in vals if v is not None and math.isfinite(v)], float)
    if not a.size:
        return {"n": 0}
    return {
        "n": int(a.size),
        "best": float(a.max()),
        "mean": float(a.mean()),
        "median": float(np.median(a)),
        "worst": float(a.min()),
    }


def read_cell(d: Path) -> dict:
    group = {}
    g = d / "w300_group.json"
    if g.exists():
        try:
            group = json.loads(g.read_text())
        except Exception as e:  # a half-written stamp must not take the readout down
            group = {"_unreadable": str(e)}

    rows = []
    for f in sorted(d.glob("*_meta.json")):
        try:
            m = json.loads(f.read_text())
        except Exception:
            continue
        c = m.get("val_contrast") or {}
        r, b = c.get("r_diff"), c.get("slope")
        disp = (r / b) if (r is not None and b not in (None, 0) and math.isfinite(b)) else None
        rows.append(
            {
                "model_id": m.get("model_id"),
                "n_params": m.get("n_params"),
                "val_pearson": m.get("val_pearson"),
                "test_oracle_pearson": m.get("test_oracle_pearson"),
                "contrast": m.get("val_contrast_recovered"),
                "r_diff": r,
                "slope": b,
                "var_diff_true": c.get("var_diff"),
                # sd(pred diff)/sd(true diff); 1.0 = calibrated spread
                "disp_ratio": disp,
                "pred_var_diff": (
                    disp * disp * c["var_diff"]
                    if disp is not None and c.get("var_diff") is not None
                    else None
                ),
                "r2_explained": c.get("r2_explained"),
                # run_status vocabulary. Absent is NOT False: it is recorded as missing.
                "stop_reason": m.get("stop_reason", "MISSING"),
                "truncated_by_time": m.get("truncated_by_time", "MISSING"),
                "converged": m.get("converged", "MISSING"),
                "epochs_trained": m.get("epochs_trained"),
                "epochs_requested": m.get("epochs_requested"),
                "time_cap_s": m.get("time_cap_s"),
                "train_time_sec": m.get("train_time_sec"),
                "gpu": m.get("gpu"),
                "D": m.get("D"),
                "task": m.get("task"),
            }
        )

    nfail = 0
    fr = d / "failed_runs.jsonl"
    if fr.exists():
        nfail = sum(1 for ln in fr.read_text().splitlines() if ln.strip())

    stops: dict[str, int] = {}
    for r_ in rows:
        stops[str(r_["stop_reason"])] = stops.get(str(r_["stop_reason"]), 0) + 1

    trunc = [r_ for r_ in rows if r_["truncated_by_time"] is True]
    known_trunc = [r_ for r_ in rows if isinstance(r_["truncated_by_time"], bool)]
    ep_frac = [
        r_["epochs_trained"] / r_["epochs_requested"]
        for r_ in rows
        if r_.get("epochs_trained") and r_.get("epochs_requested")
    ]
    # The ar195 confound statistic, recomputed the same way.
    lp = [math.log10(r_["n_params"]) for r_ in known_trunc if r_.get("n_params")]
    tr = [1.0 if r_["truncated_by_time"] else 0.0 for r_ in known_trunc if r_.get("n_params")]

    return {
        "cell": d.name,
        "path": str(d),
        "group": {
            k: group.get(k)
            for k in (
                "wave",
                "axis",
                "cell",
                "D",
                "arm",
                "gpu_class_pinned",
                "gpu_name",
                "model_max_min",
                "base_cap_min",
                "max_params",
                "budget_hours",
                "rounds",
                "per_round",
                "slurm_job",
                "corpus",
                "baseline_to_beat",
            )
            if k in group
        },
        "n_models": len(rows),
        "n_failed_runs": nfail,
        "stop_reason_counts": stops,
        "unknown_or_missing_stop": sum(
            v for k, v in stops.items() if k in ("unknown", "MISSING", "None")
        ),
        "n_truncated": len(trunc),
        "n_with_known_truncation_flag": len(known_trunc),
        "frac_truncated": len(trunc) / len(known_trunc) if known_trunc else float("nan"),
        "epoch_fraction": summarise(ep_frac),
        "corr_log10params_truncated": pearson(lp, tr),
        "val_pearson": summarise([r_["val_pearson"] for r_ in rows]),
        "test_oracle_pearson": summarise([r_["test_oracle_pearson"] for r_ in rows]),
        "contrast_recovered": summarise([r_["contrast"] for r_ in rows]),
        "disp_ratio": summarise([r_["disp_ratio"] for r_ in rows]),
        "pred_var_diff": summarise([r_["pred_var_diff"] for r_ in rows]),
        "n_params": summarise([float(r_["n_params"]) for r_ in rows if r_.get("n_params")]),
        "models": rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("globs", nargs="+")
    ap.add_argument("--out", required=True)
    ns = ap.parse_args()

    cells = []
    for g in ns.globs:
        p = Path(g)
        for d in sorted(p.parent.glob(p.name)):
            if d.is_dir():
                cells.append(read_cell(d))

    waves: dict[str, dict] = {}
    for c in cells:
        w = c["group"].get("wave") or c["cell"][:4]
        waves.setdefault(w, {"cells": [], "models": []})
        waves[w]["cells"].append(c["cell"])
        waves[w]["models"].extend(c["models"])

    roll = {}
    for w, v in waves.items():
        rows = v["models"]
        known = [r for r in rows if isinstance(r["truncated_by_time"], bool)]
        trunc = [r for r in known if r["truncated_by_time"]]
        stops: dict[str, int] = {}
        for r in rows:
            stops[str(r["stop_reason"])] = stops.get(str(r["stop_reason"]), 0) + 1
        lp = [math.log10(r["n_params"]) for r in known if r.get("n_params")]
        tv = [1.0 if r["truncated_by_time"] else 0.0 for r in known if r.get("n_params")]
        ep = [
            r["epochs_trained"] / r["epochs_requested"]
            for r in rows
            if r.get("epochs_trained") and r.get("epochs_requested")
        ]
        roll[w] = {
            "n_cells": len(v["cells"]),
            "cells": v["cells"],
            "n_models": len(rows),
            "stop_reason_counts": stops,
            "n_truncated": len(trunc),
            "n_with_known_flag": len(known),
            "frac_truncated": len(trunc) / len(known) if known else float("nan"),
            "corr_log10params_truncated": pearson(lp, tv),
            "epoch_fraction": summarise(ep),
            "val_pearson": summarise([r["val_pearson"] for r in rows]),
            "test_oracle_pearson": summarise([r["test_oracle_pearson"] for r in rows]),
            "contrast_recovered": summarise([r["contrast"] for r in rows]),
            "disp_ratio": summarise([r["disp_ratio"] for r in rows]),
            "pred_var_diff": summarise([r["pred_var_diff"] for r in rows]),
            "by_D": {},
        }
        for dsz in sorted({r.get("D") for r in rows if r.get("D")}):
            sub = [r for r in rows if r.get("D") == dsz]
            k = [r for r in sub if isinstance(r["truncated_by_time"], bool)]
            roll[w]["by_D"][str(dsz)] = {
                "n_models": len(sub),
                "n_truncated": sum(1 for r in k if r["truncated_by_time"]),
                "n_with_known_flag": len(k),
                "val_pearson": summarise([r["val_pearson"] for r in sub]),
                "contrast_recovered": summarise([r["contrast"] for r in sub]),
                "test_oracle_pearson": summarise([r["test_oracle_pearson"] for r in sub]),
                "pred_var_diff": summarise([r["pred_var_diff"] for r in sub]),
            }

    out = {"waves": roll, "cells": cells}
    Path(ns.out).write_text(json.dumps(out, indent=1))

    for w, v in sorted(roll.items()):
        print(f"\n=== {w}: {v['n_models']} models in {v['n_cells']} cells ===")
        print(f"  stop_reason {v['stop_reason_counts']}")
        print(
            f"  truncated {v['n_truncated']}/{v['n_with_known_flag']} "
            f"= {v['frac_truncated']:.3f}  corr(log10 params,trunc)="
            f"{v['corr_log10params_truncated']:.3f}"
        )
        print(f"  epoch fraction {v['epoch_fraction']}")
        print(f"  val_pearson {v['val_pearson']}")
        print(f"  contrast {v['contrast_recovered']}")
        print(f"  pred_var_diff {v['pred_var_diff']}  disp_ratio {v['disp_ratio']}")
        for dsz, s in v["by_D"].items():
            print(f"   D={dsz}: {s}")
    for c in cells:
        print(
            f"\n-- {c['cell']}: {c['n_models']} models, failed {c['n_failed_runs']}, "
            f"cap {c['group'].get('model_max_min') or c['group'].get('base_cap_min')} min, "
            f"max_params {c['group'].get('max_params')}, gpu {c['group'].get('gpu_class_pinned')}"
        )
        print(f"   stops {c['stop_reason_counts']} trunc {c['frac_truncated']}")
        print(f"   val {c['val_pearson']}")
        print(f"   contrast {c['contrast_recovered']}")
        for m in c["models"]:
            print(
                f"     {m['model_id']}: p={m['n_params']} val={m['val_pearson']} "
                f"testorc={m['test_oracle_pearson']} contrast={m['contrast']} "
                f"ep={m['epochs_trained']}/{m['epochs_requested']} stop={m['stop_reason']} "
                f"cap_s={m['time_cap_s']} t={m['train_time_sec']} "
                f"disp={m['disp_ratio']} pvd={m['pred_var_diff']}"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
