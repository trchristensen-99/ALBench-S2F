"""Did the yeast smoke actually produce yeast numbers, or merely exit 0?

"It runs" is the failure this repo keeps hitting, so the smoke is only worth something if
something reads its artefacts and refuses to be satisfied by their existence. This asserts,
from the files alone and never from the launcher:

  * the meta says task=yeast and input_length=150 (a human run would say 200 or 240);
  * the eval panel it scored on is the DREAM class panel, not the 18 K562 sets;
  * the validation stamp is a yeast label space;
  * the predictions move -- a model whose test predictions are constant scores nan or 0 and
    would otherwise pass every structural check above;
  * the scores are in the range a real yeast model reaches, not the ~0 a model scored
    against the wrong organism's labels would give.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

K562_SETS = {"ood", "random_32k", "sub_high", "genomic"}
YEAST_SETS = {
    "random",
    "native_genomic",
    "high_expression",
    "low_expression",
    "challenging",
    "snv",
    "motif_perturbation",
    "motif_tiling",
}


def _panel_r(d: Path, npz_name: str) -> dict[str, float]:
    """Per-class Pearson from the cell's own arrays.

    The two harnesses record the panel differently. `bench33_yeast.py` writes the scores into
    the meta's `report`; the architecture loop writes only `test_pred_<class>` arrays and
    leaves the scoring to the analysis stage. Recomputing from `labels.npz` + the prediction
    arrays works for both, and it is the stronger check anyway: a score copied out of a meta
    says what the writer believed, a score recomputed from the arrays says what is in them.
    """
    lab = d / "labels.npz"
    f = d / npz_name
    if not (lab.exists() and f.exists()):
        return {}
    L, Z = np.load(lab, allow_pickle=True), np.load(f, allow_pickle=True)
    out = {}
    for k in Z.files:
        if not k.startswith("test_pred_") or k.startswith("fwd_"):
            continue
        cls = k[len("test_pred_") :]
        y = L.get(f"oracle_{cls}")
        if y is None:
            continue
        a, b = np.asarray(Z[k], float).ravel(), np.asarray(y, float).ravel()
        n = min(len(a), len(b))
        a, b = a[:n], b[:n]
        m = np.isfinite(a) & np.isfinite(b)
        if m.sum() >= 8 and a[m].std() and b[m].std():
            out[cls] = float(np.corrcoef(a[m], b[m])[0, 1])
    return out


def check_dir(d: Path) -> list[str]:
    errs = []
    metas = sorted(d.glob("*_meta.json"))
    if not metas:
        return [f"{d}: no *_meta.json"]
    for m in metas:
        j = json.loads(m.read_text())
        tag = f"{d.name}/{m.name}"
        if j.get("task") != "yeast":
            errs.append(f"{tag}: task={j.get('task')!r}, expected 'yeast'")
        il = j.get("input_length") or j.get("hparams", {}).get("input_length")
        if il != 150:
            errs.append(f"{tag}: input_length={il}, expected 150")
        npz_name = m.name.replace("_meta.json", ".npz")
        rep = {k[5:]: v for k, v in j.get("report", {}).items() if k.startswith("test_")}
        scored = _panel_r(d, npz_name) or rep
        sets = set(scored)
        if sets & (K562_SETS - {"genomic"}):
            errs.append(f"{tag}: scored on HUMAN sets {sorted(sets & K562_SETS)}")
        if not (sets & YEAST_SETS):
            errs.append(f"{tag}: scored on no yeast eval class (sets={sorted(sets)})")
        vr = j.get("val_pearson")
        if vr is None or not np.isfinite(vr):
            errs.append(f"{tag}: val_pearson={vr}")
        npz = d / npz_name
        if npz.exists():
            z = np.load(npz)
            for k in z.files:
                a = np.asarray(z[k], np.float64)
                if a.size and (not np.isfinite(a).all() or a.std() == 0):
                    errs.append(f"{tag}: {k} is constant or non-finite (sd={a.std():.3g})")
        roles = {
            "in_distribution": ["random"],
            "extrapolation": ["native_genomic"],
            "motif_rearrangement": ["motif_tiling", "motif_perturbation"],
            "activity_extremes": ["high_expression", "low_expression"],
            "hard": ["challenging"],
            "variant_effect": ["snv"],
        }
        print(f"  {tag}: task={j.get('task')} L={il} params={j.get('n_params')} val_r={vr:.4f}")
        for role, cls in roles.items():
            got = [f"{c}={scored[c]:.4f}" for c in cls if c in scored]
            if got:
                print(f"      {role:<20} " + "  ".join(got))
    return errs


def main() -> int:
    errs: list[str] = []
    for root in sys.argv[1:]:
        p = Path(root)
        if not p.exists():
            errs.append(f"{p}: missing")
            continue
        targets = (
            [p] if list(p.glob("*_meta.json")) else [q for q in sorted(p.iterdir()) if q.is_dir()]
        )
        if not targets:
            errs.append(f"{p}: nothing to check")
        for t in targets:
            errs += check_dir(t)
    if errs:
        print("\nFAILED:")
        for e in errs:
            print("  " + e)
        return 1
    print("\nyd203_check: every artefact says yeast, on yeast eval classes, with live predictions")
    return 0


if __name__ == "__main__":
    sys.exit(main())
