"""yd232: read the standardisation A/B back out of the artefacts.

Nothing here is taken from the launcher. Each model's own meta supplies n_out, the label
source, whether the loss was weighted and with what, and the endpoints; `labels.npz` supplies
the validation column count, and the contrast is RECOMPUTED from the saved prediction arrays
and checked against the figure the meta stored. A disagreement between the two is the thing
this script exists to catch -- a stored number that no longer follows from the arrays beside
it means the evaluator and the artefact have drifted apart.

    python scratchpad/dec24/yd232_report.py <out_root>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from albench.core.contrast import contrast_metrics  # noqa: E402

fail = 0


def read_cell(d: Path):
    global fail
    lab = np.load(d / "labels.npz", allow_pickle=True)
    yva = np.asarray(lab["val_labels"], np.float64)
    vcols = 1 if yva.ndim == 1 else yva.shape[1]
    rows = []
    for mp in sorted(d.glob("*_meta.json")):
        m = json.loads(mp.read_text())
        name = m["model_id"]
        z = np.load(d / f"{name}.npz", allow_pickle=True)
        vp = np.asarray(z["val_pred"], np.float64)
        if m.get("n_out") != vcols:
            print(f"  FAIL {name}: meta n_out={m.get('n_out')} but val_labels has {vcols}")
            fail = 1
        c = contrast_metrics(vp, yva) if vcols == 2 else None
        stored = m.get("val_contrast") or {}
        if c is not None and stored:
            for k in ("r_diff", "recovered", "slope", "r2_explained"):
                if not np.isclose(c[k], stored.get(k, np.nan), rtol=1e-3, atol=1e-5):
                    print(f"  FAIL {name}: {k} recomputed {c[k]:.6f} vs stored {stored.get(k)}")
                    fail = 1
        ls = m.get("loss_standardization") or {}
        rows.append(
            {
                "model": name,
                "seed": m.get("seed"),
                "label_source": m.get("label_source"),
                "corpus": Path(m.get("pool", "")).name,
                "n_out": m.get("n_out"),
                "val_cols": vcols,
                "std_applied": ls.get("applied"),
                "weights": ls.get("weights"),
                "train_var": ls.get("train_var"),
                "val_r": m.get("val_pearson"),
                "per_col": m.get("val_pearson_per_col"),
                "best_epoch": m.get("best_epoch"),
                "epochs_run": m.get("epochs_run"),
                "params": m.get("n_params"),
                "n_train": m.get("n_train") or m.get("D"),
                "contrast": c,
                "panel": {k[5:]: v for k, v in (m.get("report") or {}).items() if k[:5] == "test_"},
            }
        )
    return rows


def agg(vals):
    v = [x for x in vals if x is not None and np.isfinite(x)]
    if not v:
        return float("nan"), float("nan")
    return float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0


def main(root: Path) -> int:
    cells = sorted(p for p in root.iterdir() if p.is_dir() and (p / "labels.npz").exists())
    if not cells:
        print(f"no cells under {root}")
        return 2
    summary = {}
    for d in cells:
        rows = read_cell(d)
        if not rows:
            continue
        arm = "standardised" if rows[0]["std_applied"] else "unweighted"
        # Keyed by training-set size as well as arm: one out_root can hold the 30k and the
        # 100k pair, and keying on the arm alone would quietly average two experiments.
        size = rows[0]["n_train"]
        print(f"\n=== {d.name}  [{arm}, D={size:,}]  {len(rows)} model(s)")
        r0 = rows[0]
        print(
            f"    label_source={r0['label_source']}  corpus={r0['corpus']}  "
            f"n_out={r0['n_out']} val_cols={r0['val_cols']}  params={r0['params']:,}"
        )
        print(f"    loss weights={r0['weights']}  train var={r0['train_var']}")
        for r in rows:
            c = r["contrast"] or {}
            pc = r["per_col"] or []
            print(
                f"    {r['model']} seed={r['seed']} ep {r['best_epoch']}/{r['epochs_run']}  "
                f"val {r['val_r']:.4f}  per-cond "
                + "/".join(f"{x:.4f}" for x in pc)
                + (
                    f"  r_diff {c['r_diff']:.4f} recovered {c['recovered']:.4f} "
                    f"(r2 {c['r2_from_corr']:.4f} x var {c['var_diff']:.4f}) "
                    f"r2_expl {c['r2_explained']:.4f} slope {c['slope']:.3f}"
                    if c
                    else ""
                )
            )
        summary[(size, arm)] = {
            "n": len(rows),
            "val_r": agg([r["val_r"] for r in rows]),
            "col0": agg([(r["per_col"] or [None])[0] for r in rows]),
            "col1": agg([(r["per_col"] or [None, None])[1] for r in rows]),
            "recovered": agg([(r["contrast"] or {}).get("recovered") for r in rows]),
            "r_diff": agg([(r["contrast"] or {}).get("r_diff") for r in rows]),
            "r2_explained": agg([(r["contrast"] or {}).get("r2_explained") for r in rows]),
            "slope": agg([(r["contrast"] or {}).get("slope") for r in rows]),
            "var_diff": agg([(r["contrast"] or {}).get("var_diff") for r in rows]),
            "panel": {
                k: agg([r["panel"].get(k) for r in rows]) for k in sorted(rows[0]["panel"] or {})
            },
        }
    for size in sorted({s for s, _ in summary}):
        a, b = (size, "unweighted"), (size, "standardised")
        if a not in summary or b not in summary:
            print(f"\n(D={size:,}: only one arm present; the A/B table needs both)")
            continue
        print(
            f"\n=== A/B at D={size:,}, mean +- sd over seeds "
            f"({summary[a]['n']} vs {summary[b]['n']})"
        )
        print(f"{'endpoint':>16s} {'unweighted':>20s} {'standardised':>20s} {'delta':>10s}")
        for k in ("val_r", "col0", "col1", "r_diff", "recovered", "r2_explained", "slope"):
            ma, sa = summary[a][k]
            mb, sb = summary[b][k]
            print(f"{k:>16s} {ma:>12.4f} +-{sa:.4f} {mb:>12.4f} +-{sb:.4f} {mb - ma:>+10.4f}")
        print(f"{'var_diff':>16s} {summary[a]['var_diff'][0]:>12.4f} (a property of the data)")
        print(f"\n{'panel class':>20s} {'unweighted':>12s} {'standardised':>14s} {'delta':>10s}")
        for k in summary[a]["panel"]:
            ma = summary[a]["panel"][k][0]
            mb = summary[b]["panel"].get(k, (float("nan"), 0))[0]
            print(f"{k:>20s} {ma:>12.4f} {mb:>14.4f} {mb - ma:>+10.4f}")
    print(f"\nyd232 report fail={fail}")
    return fail


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
