"""Did a yeast cell really run on the two-condition target, or merely exit 0?

The successor to `yd203_check.py`, which was written when every yeast run had one label
column. It asserted `task=yeast` and `input_length=150` and then recomputed each eval class's
r by RAVELLING the prediction array -- which for a (N, 2) prediction correlates the first N
interleaved values against N single-condition labels and reports a plausible number for a
comparison nobody made. That is the same class of silent failure the two-condition work
exists to remove, so the check had to learn the shape too.

Everything here comes out of the cell's OWN artefacts -- `config.json`, `labels.npz`, the
`*_meta.json` and the prediction `.npz` -- and never out of the launcher. The settings this
repo has had silently wrong all printed correctly at launch.

What it asserts:

  * `task=yeast` and `input_length=150` in every meta (a human run says 200 or 240);
  * `n_out` matches the VALIDATION label column count read from labels.npz -- the pair that
    was wrong for a week on the human side;
  * on a two-condition cell, the per-condition r, the difference r and the contrast endpoint
    r2_diff x var(diff) are all RECOMPUTED from the arrays, not read out of the meta, and the
    meta's own figure is checked against the recomputation;
  * the eval panel is the DREAM class panel, not the 18 K562 sets, and a two-condition model
    is scored on it through one named column;
  * predictions move: a constant prediction array passes every structural check above and
    scores nan or 0.

    python scratchpad/dec24/yd207_check.py <cell-or-parent-dir> [...] [--n_out N]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from albench.core.contrast import contrast_metrics, format_contrast  # noqa: E402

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
ROLES = {
    "in_distribution": ["random"],
    "extrapolation": ["native_genomic"],
    "motif_rearrangement": ["motif_tiling", "motif_perturbation"],
    "activity_extremes": ["high_expression", "low_expression"],
    "hard": ["challenging"],
    "variant_effect": ["snv"],
}


def _r(a, b) -> float:
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 8 or a[m].std() == 0 or b[m].std() == 0:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def _cols(y) -> int:
    return 1 if np.ndim(y) == 1 else int(np.shape(y)[1])


def check_dir(d: Path, want_n_out: int | None) -> list[str]:
    errs: list[str] = []
    metas = sorted(d.glob("*_meta.json"))
    if not metas:
        return [f"{d}: no *_meta.json"]
    lab_p = d / "labels.npz"
    if not lab_p.exists():
        return [f"{d}: no labels.npz -- nothing can be recomputed from the arrays"]
    L = np.load(lab_p, allow_pickle=True)
    vlab = np.asarray(L["val_labels"], np.float64)
    vcols = _cols(vlab)
    print(f"  {d.name}: labels.npz val_labels {vlab.shape} -> {vcols} condition column(s)")

    for m in metas:
        j = json.loads(m.read_text())
        tag = f"{d.name}/{m.name}"
        if j.get("task") != "yeast":
            errs.append(f"{tag}: task={j.get('task')!r}, expected 'yeast'")
        il = j.get("input_length") or j.get("hparams", {}).get("input_length")
        if il != 150:
            errs.append(f"{tag}: input_length={il}, expected 150")
        n_out = j.get("n_out")
        # THE check. n_out and the validation column count must agree, and both come from
        # artefacts: a launcher that claimed --n_out 2 while the cache had one column is
        # exactly the week-long failure this is here to make impossible to repeat.
        if n_out != vcols:
            errs.append(f"{tag}: n_out={n_out} but labels.npz val_labels has {vcols} column(s)")
        if want_n_out is not None and n_out != want_n_out:
            errs.append(f"{tag}: n_out={n_out}, expected {want_n_out}")

        npz_p = d / m.name.replace("_meta.json", ".npz")
        if not npz_p.exists():
            errs.append(f"{tag}: no prediction npz")
            continue
        Z = np.load(npz_p, allow_pickle=True)
        vp = np.asarray(Z["val_pred"], np.float64)
        if _cols(vp) != vcols:
            errs.append(f"{tag}: val_pred {vp.shape} against val_labels {vlab.shape}")
            continue

        if vcols == 1:
            vr = _r(vp, vlab)
            line = f"val_r={vr:.4f}"
        else:
            per = [_r(vp[:, k], vlab[:, k]) for k in range(vcols)]
            line = "val_r/col=" + ",".join(f"{v:.4f}" for v in per)
            if vcols == 2:
                c = contrast_metrics(vp, vlab)
                line += "  " + format_contrast(c)
                if not np.isfinite(c["recovered"]):
                    errs.append(f"{tag}: contrast endpoint is not finite")
                # The meta's own number, checked against the recomputation. A figure copied
                # out of a meta says what the writer believed; one recomputed from the arrays
                # says what is in them.
                mr = j.get("val_contrast_recovered")
                if mr is None:
                    errs.append(f"{tag}: meta has no val_contrast_recovered")
                elif abs(float(mr) - c["recovered"]) > 1e-4:
                    errs.append(
                        f"{tag}: meta val_contrast_recovered={mr:.6f} but the arrays give "
                        f"{c['recovered']:.6f}"
                    )
            # A two-condition model is scored on the single-condition panel through one
            # column, and WHICH column has to be in the artefact or it cannot be audited.
            if j.get("panel_scored_column") is None and j.get("test_scored_column") is None:
                errs.append(f"{tag}: no panel/test_scored_column stamped on a {vcols}-col run")

        # The eval panel, recomputed from the arrays, through column 0 where the model has
        # more than one. Scoring on the wrong organism's labels gives ~0 everywhere.
        scored: dict[str, float] = {}
        for k in Z.files:
            if not k.startswith("test_pred_") or k.startswith("fwd_"):
                continue
            cls = k[len("test_pred_") :]
            y = L.get(f"oracle_{cls}")
            if y is None:
                continue
            pk = np.asarray(Z[k], np.float64)
            scored[cls] = _r(pk[:, 0] if _cols(pk) > 1 else pk, y)
        sets = set(scored)
        if sets & (K562_SETS - {"genomic"}):
            errs.append(f"{tag}: scored on HUMAN sets {sorted(sets & K562_SETS)}")
        if not (sets & YEAST_SETS):
            errs.append(f"{tag}: scored on no yeast eval class (sets={sorted(sets)})")
        for k in Z.files:
            arr = np.asarray(Z[k], np.float64)
            if arr.size and (not np.isfinite(arr).all() or arr.std() == 0):
                errs.append(f"{tag}: {k} is constant or non-finite (sd={arr.std():.3g})")

        print(f"    {m.name}: n_out={n_out} L={il} params={j.get('n_params')}  {line}")
        for role, cls in ROLES.items():
            got = [f"{c}={scored[c]:.4f}" for c in cls if c in scored]
            if got:
                print(f"        {role:<20} " + "  ".join(got))
    return errs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dirs", nargs="+")
    ap.add_argument(
        "--n_out",
        type=int,
        default=None,
        help="the condition count this run was supposed to have. Left unset, n_out is only "
        "required to agree with the validation labels, which is the check that matters.",
    )
    a = ap.parse_args()
    errs: list[str] = []
    for root in a.dirs:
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
            errs += check_dir(t, a.n_out)
    if errs:
        print("\nFAILED:")
        for e in errs:
            print("  " + e)
        return 1
    print("\nyd207_check: every artefact says yeast, agrees on its condition count, scores on")
    print("yeast eval classes through a named column, and has live predictions.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
