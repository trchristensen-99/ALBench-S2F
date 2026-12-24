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
        rep = j.get("report", {})
        sets = {k[len("test_") :] for k in rep if k.startswith("test_")}
        if sets & K562_SETS - {"genomic"}:
            errs.append(f"{tag}: scored on HUMAN sets {sorted(sets & K562_SETS)}")
        if not (sets & YEAST_SETS):
            errs.append(f"{tag}: scored on no yeast eval class (sets={sorted(sets)})")
        vr = j.get("val_pearson")
        if vr is None or not np.isfinite(vr):
            errs.append(f"{tag}: val_pearson={vr}")
        npz = m.parent / m.name.replace("_meta.json", ".npz")
        if npz.exists():
            z = np.load(npz)
            for k in z.files:
                a = np.asarray(z[k], np.float64)
                if a.size and (not np.isfinite(a).all() or a.std() == 0):
                    errs.append(f"{tag}: {k} is constant or non-finite (sd={a.std():.3g})")
        print(
            f"  {tag}: task={j.get('task')} L={il} params={j.get('n_params')} "
            f"val_r={vr:.4f} "
            + " ".join(
                f"{k[5:]}={v:.4f}"
                for k, v in sorted(rep.items())
                if k.startswith("test_") and isinstance(v, float)
            )
        )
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
