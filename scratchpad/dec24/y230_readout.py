"""y230: did proposer-side choices move the yeast architecture search? Pre-committed readout.

WRITTEN AND COMMITTED BEFORE THE ARMS FINISHED, on purpose. The endpoints, the quality floor
and the decision rule below are the ones the wave is judged on; anything computed afterwards
is exploratory and has to say so. Three things in here are not style, they are the three ways
this exact comparison has already produced a false result in this project:

  1. THE BASELINE IS A REPLICATE OF THE SAME CONFIGURATION. Two models from the same search
     cell share a proposer context and an elite lineage, and on the human wave within-cell
     pairs sat +0.0227 above independent replicates. So every between-arm number here is read
     against WITHIN-ARM, ACROSS-CELL pairs, never against within-cell pairs. Within-cell pairs
     are printed, labelled, and excluded from every comparison -- their only job is to show
     the gap is still there on yeast.

  2. THE QUALITY FLOOR COMES FIRST. Without one, the "most complementary" models are the
     unconverged ones: on the human wave kept-member mean residual r was 0.808 against 0.798
     over all candidates, i.e. the gate selected AGAINST quality. The floor is applied before
     any diversity number exists. It is NOT 0.95 -- that is the K562 number; the yeast scale
     is different (a verified reference cell reached val 0.8017 at this D) and the floor is
     set from that, with a pooled-percentile floor as the declared sensitivity analysis.

  3. EVERY SETTING IS READ FROM THE CELL'S OWN ARTEFACTS. The arm a cell belongs to is
     confirmed from `config.json` (the context file it was actually given, --elites, --style),
     not from its directory name, and `n_out` is checked against the validation column count
     in labels.npz. Six settings in this loop have been silently wrong while the launcher
     printed the right thing.

PRE-COMMITTED ENDPOINTS
  P1 performance  cell-best validation Pearson (mean over the two condition columns).
                  Arm mean, against the pooled within-arm sd across replicate cells.
  P2 diversity    mean pairwise residual correlation between floor-passing models in
                  DIFFERENT cells. Within-arm across-cell is the floor; between-arm is the
                  effect. Lower = more complementary.
  S1 contrast     r2_diff x var(diff) on validation, cell max and arm mean. SECONDARY: the
                  wave is pinned to one commit (y230/PINNED_SHA) while the yeast loss and
                  label scaling are under active change, so this is the endpoint most likely
                  to be superseded. All 18 cells share the pin, so the ARM comparison holds
                  even if the absolute number moves.
  S2 panel        native_genomic (the yeast extrapolation endpoint) and high_expression (the
                  class extra random data does not fix). Both are small and noisy; reported
                  with their n.
  S3 efficiency   best val r per million parameters, and median parameters per arm.
  G  guards       models trained per cell, proposals discarded, fraction truncated by the
                  wall cap, proposer model, n_out vs validation columns, input length.
  M  mechanism    did the content LAND? Counts of the specific constructs the Prix Fixe text
                  names (Bi-LSTM, squeeze-excitation, grouped convolution, parallel k=9/k=15
                  stems, EfficientNet blocks, Macaron/Proformer attention) and of the recipe
                  values it quotes (AdamW, wd 0.01, max lr 0.005, batch 1024, 80 epochs,
                  one-cycle). A null on P1/P2 means something different depending on whether
                  these moved: content that changed the proposals and not the scores is a
                  real negative, content that changed nothing is an unread prompt.

DECISION RULE, pre-committed. Call an arm different from `base` on an endpoint only if the
arm-mean difference exceeds 2 x the pooled within-arm sd of that endpoint across replicate
cells. Otherwise report the difference with its interval and call it a null. `prixfixe` is
only claimed as domain knowledge if it also beats `placebo` by the same rule -- otherwise any
gain is length and authority, which is the framing axis the human wave already closed.

    python scratchpad/dec24/y230_readout.py <out-root>/y230 [--min_r 0.75]
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

ARMS = ("base", "prixfixe", "placebo", "elites", "framing")

#: Constructs the Prix Fixe text names, as regexes over a proposal's idea + why + source.
MECHANISMS = {
    "bilstm": r"bidirectional|bi-?lstm|nn\.LSTM|nn\.GRU",
    "squeeze_excite": r"squeeze|\bSE\b|se_block|excitation",
    "grouped_conv": r"groups\s*=\s*(?!1\b)\d+",
    "parallel_stem_9_15": r"kernel_size\s*=\s*9\b[\s\S]{0,400}kernel_size\s*=\s*15\b",
    "efficientnet": r"efficientnet|mbconv|inverted residual",
    "attention": r"MultiheadAttention|self-?attention|transformer|proformer|macaron",
    "global_avg_pool": r"AdaptiveAvgPool|mean\(dim\s*=\s*-?\d\)|global average",
}
#: Recipe values the Prix Fixe text quotes, as read off the stored train_config.
RECIPE_TARGETS = {
    "adamw": lambda tc: str(tc.get("optimizer", "")).lower() == "adamw",
    "wd_0.01": lambda tc: abs(float(tc.get("weight_decay", 0) or 0) - 0.01) < 1e-9,
    "lr_0.005": lambda tc: abs(float(tc.get("lr", 0) or 0) - 0.005) < 1e-9,
    "batch_1024": lambda tc: int(tc.get("batch_size", 0) or 0) == 1024,
    "epochs_80": lambda tc: int(tc.get("epochs", 0) or 0) == 80,
    "onecycle": lambda tc: "onecycle" in str(tc.get("lr_schedule", "")).lower(),
}


def _cols(y) -> int:
    return 1 if np.ndim(y) == 1 else int(np.shape(y)[1])


def _r(a, b) -> float:
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 8 or a[m].std() == 0 or b[m].std() == 0:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def arm_of(cfg: dict) -> str:
    """The arm a cell is in, from what it was actually given -- never from its name.

    A directory called ``y230_prixfixe_r2`` whose config carries no ``context_file`` is a
    control cell with a misleading name, and that is precisely the mistake worth catching.
    """
    a = cfg.get("args", {})
    ctx = Path(str(a.get("context_file") or "")).name
    if ctx.startswith("y230_ctx_prixfixe"):
        return "prixfixe"
    if ctx.startswith("y230_ctx_placebo"):
        return "placebo"
    if ctx:
        return f"unknown_context:{ctx}"
    if int(a.get("elites") or 0) > 0:
        return "elites"
    if str(a.get("style", "none")) != "none":
        return "framing"
    return "base"


def load_cell(d: Path) -> dict | None:
    cfg_p, lab_p = d / "config.json", d / "labels.npz"
    if not cfg_p.exists() or not lab_p.exists():
        return None
    cfg = json.loads(cfg_p.read_text())
    L = np.load(lab_p, allow_pickle=True)
    vlab = np.asarray(L["val_labels"], np.float64)
    vcols = _cols(vlab)
    sources = {}
    for jl in ("history.jsonl", "models.jsonl", "proposals.jsonl"):
        p = d / jl
        if p.exists():
            for line in p.read_text().splitlines():
                try:
                    h = json.loads(line)
                except Exception:
                    continue
                if h.get("model_id"):
                    sources[h["model_id"]] = h.get("source") or ""
    models = []
    for m in sorted(d.glob("*_meta.json")):
        j = json.loads(m.read_text())
        npz = d / m.name.replace("_meta.json", ".npz")
        if not npz.exists():
            continue
        Z = np.load(npz, allow_pickle=True)
        vp = np.asarray(Z["val_pred"], np.float64)
        if _cols(vp) != vcols:
            print(f"  !! {d.name}/{m.name}: val_pred {vp.shape} vs val_labels {vlab.shape}")
            continue
        per = [_r(vp[:, k], vlab[:, k]) for k in range(vcols)] if vcols > 1 else [_r(vp, vlab)]
        # Residual on the STANDARDISED columns: an unstandardised residual on two columns of
        # different spread is dominated by the wider one, which is the same mistake that let a
        # difference head never leave its initialisation (YEAST_HANDOFF 2.2).
        res = (vp - vlab) if vcols == 1 else (vp - vlab) / (vlab.std(axis=0) + 1e-12)
        panel = {}
        for k in Z.files:
            if not k.startswith("test_pred_") or k.startswith("fwd_"):
                continue
            cls = k[len("test_pred_") :]
            y = L.get(f"oracle_{cls}")
            if y is None:
                continue
            pk = np.asarray(Z[k], np.float64)
            panel[cls] = _r(pk[:, 0] if _cols(pk) > 1 else pk, y)
        models.append(
            {
                "model_id": j.get("model_id", m.stem),
                "val_r": float(np.mean(per)),
                "val_r_per_col": per,
                "n_params": int(j.get("n_params") or 0),
                "truncated": bool(j.get("truncated_by_time") or j.get("truncated") or False),
                "epochs": j.get("epochs_trained") or j.get("epochs"),
                "contrast": j.get("val_contrast_recovered"),
                "task": j.get("task"),
                "n_out": j.get("n_out"),
                "input_length": j.get("input_length"),
                "train_config": j.get("train_config") or {},
                "text": " ".join(
                    str(x)
                    for x in (
                        j.get("idea", ""),
                        j.get("why", ""),
                        sources.get(j.get("model_id"), ""),
                    )
                ),
                "residual": res.ravel(),
                "panel": panel,
            }
        )
    return {
        "dir": d,
        "name": d.name,
        "arm": arm_of(cfg),
        "cfg": cfg,
        "vcols": vcols,
        "models": models,
        "n_val": len(vlab),
    }


def guards(cells: list[dict]) -> list[str]:
    errs = []
    for c in cells:
        a = c["cfg"].get("args", {})
        if a.get("task") != "yeast":
            errs.append(f"{c['name']}: task={a.get('task')!r} -- a human run, scored on human sets")
        if a.get("AL_ARCH_CONTEXT", "none") not in ("none", None):
            errs.append(f"{c['name']}: AL_ARCH_CONTEXT={a.get('AL_ARCH_CONTEXT')!r}")
        for m in c["models"]:
            if m["n_out"] != c["vcols"]:
                errs.append(
                    f"{c['name']}/{m['model_id']}: n_out={m['n_out']} vs {c['vcols']} val cols"
                )
            if m["input_length"] != 150:
                errs.append(f"{c['name']}/{m['model_id']}: input_length={m['input_length']}")
            if m["task"] != "yeast":
                errs.append(f"{c['name']}/{m['model_id']}: task={m['task']!r}")
    mdls = {str(c["cfg"].get("LLM_MODEL")) for c in cells}
    if len(mdls) > 1:
        errs.append(f"cells did not share a proposer model: {sorted(mdls)}")
    return errs


def pair_residual_r(cells: list[dict], floor: float) -> dict[str, list[float]]:
    """Residual correlations, bucketed by what differs between the two models."""
    kept = [
        (c, m) for c in cells for m in c["models"] if m["val_r"] >= floor and not m["truncated"]
    ]
    out: dict[str, list[float]] = {}
    for (ca, ma), (cb, mb) in itertools.combinations(kept, 2):
        if ca["name"] == cb["name"]:
            key = f"within-cell ({ca['arm']})"  # printed, never a baseline
        elif ca["arm"] == cb["arm"]:
            key = f"within-arm across-cell ({ca['arm']})"
        else:
            key = "between-arm " + " vs ".join(sorted((ca["arm"], cb["arm"])))
        out.setdefault(key, []).append(_r(ma["residual"], mb["residual"]))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("root")
    ap.add_argument(
        "--min_r",
        type=float,
        default=0.75,
        help="pre-committed quality floor on mean validation Pearson (~94%% of the verified "
        "reference cell's 0.8017 at this D). NOT the K562 0.95.",
    )
    ap.add_argument(
        "--floor_pct",
        type=float,
        default=0.0,
        help="declared sensitivity analysis: use this percentile of the POOLED val_r instead",
    )
    args = ap.parse_args()

    cells = [c for d in sorted(Path(args.root).glob("y230_*")) if (c := load_cell(d))]
    if not cells:
        print(f"no y230 cells under {args.root}")
        return 1

    print("=" * 100)
    print("G  GUARDS -- read from each cell's own artefacts")
    print("=" * 100)
    for c in cells:
        a = c["cfg"].get("args", {})
        tr = sum(m["truncated"] for m in c["models"])
        print(
            f"  {c['name']:<22} arm={c['arm']:<9} models={len(c['models']):>2}  "
            f"truncated={tr:>2}  n_out/valcols={c['models'][0]['n_out'] if c['models'] else '?'}"
            f"/{c['vcols']}  rounds={a.get('rounds')}x{a.get('per_round')} "
            f"elites={a.get('elites')} style={a.get('style')} "
            f"ctx={Path(str(a.get('context_file') or '-')).name}"
        )
    errs = guards(cells)
    for e in errs:
        print("  FAIL:", e)
    print(f"  {len(errs)} guard failure(s)")

    allr = np.array([m["val_r"] for c in cells for m in c["models"]], float)
    floor = float(np.nanpercentile(allr, args.floor_pct)) if args.floor_pct else args.min_r
    print(
        f"\nquality floor = {floor:.4f} on mean validation Pearson "
        f"({'pooled percentile' if args.floor_pct else 'pre-committed'}); "
        f"{int((allr >= floor).sum())}/{len(allr)} models pass, truncated models excluded too"
    )

    print("\n" + "=" * 100)
    print("P1 PERFORMANCE -- cell-best validation Pearson (mean over conditions)")
    print("=" * 100)
    best: dict[str, list[float]] = {}
    for c in cells:
        v = [m["val_r"] for m in c["models"]]
        b = max(v) if v else float("nan")
        best.setdefault(c["arm"], []).append(b)
        print(
            f"  {c['name']:<22} best={b:.4f}  median={np.median(v) if v else float('nan'):.4f}  n={len(v)}"
        )
    sds = [np.std(v, ddof=1) for v in best.values() if len(v) > 1]
    pooled_sd = float(np.sqrt(np.mean(np.square(sds)))) if sds else float("nan")
    print(f"\n  pooled WITHIN-ARM sd of cell-best (the replicate floor) = {pooled_sd:.4f}")
    base_mu = float(np.mean(best.get("base", [np.nan])))
    for arm in ARMS:
        if arm not in best:
            continue
        mu = float(np.mean(best[arm]))
        d = mu - base_mu
        verdict = "DIFFERENT" if abs(d) > 2 * pooled_sd else "null"
        print(f"  {arm:<9} mean={mu:.4f} (n={len(best[arm])})  vs base {d:+.4f}  -> {verdict}")
    if "prixfixe" in best and "placebo" in best:
        d = float(np.mean(best["prixfixe"])) - float(np.mean(best["placebo"]))
        print(
            f"  prixfixe vs PLACEBO {d:+.4f} -> "
            f"{'DIFFERENT' if abs(d) > 2 * pooled_sd else 'null'}  (the one that separates "
            f"domain content from length and authority)"
        )

    print("\n" + "=" * 100)
    print("P2 DIVERSITY -- mean pairwise residual correlation, floor applied, lower = better")
    print("=" * 100)
    buckets = pair_residual_r(cells, floor)
    for k in sorted(buckets):
        v = np.array(buckets[k], float)
        v = v[np.isfinite(v)]
        if not len(v):
            continue
        mark = (
            "   <- NOT a baseline (shared context + elite lineage)"
            if k.startswith("within-cell")
            else ""
        )
        print(f"  {k:<46} n={len(v):>5}  mean={v.mean():+.4f}  sd={v.std():.4f}{mark}")

    print("\n" + "=" * 100)
    print("S1 CONTRAST (secondary) / S2 PANEL / S3 EFFICIENCY")
    print("=" * 100)
    for arm in ARMS:
        ms = [m for c in cells if c["arm"] == arm for m in c["models"] if m["val_r"] >= floor]
        if not ms:
            continue
        con = [m["contrast"] for m in ms if m["contrast"] is not None]
        ng = [m["panel"].get("native_genomic") for m in ms if "native_genomic" in m["panel"]]
        he = [m["panel"].get("high_expression") for m in ms if "high_expression" in m["panel"]]
        pr = [m["val_r"] / max(1, m["n_params"]) * 1e6 for m in ms]
        print(
            f"  {arm:<9} kept={len(ms):>3}  contrast med={np.median(con) if con else float('nan'):.4f}  "
            f"native_genomic med={np.median(ng) if ng else float('nan'):.4f}  "
            f"high_expression med={np.median(he) if he else float('nan'):.4f}  "
            f"params med={np.median([m['n_params'] for m in ms]):,.0f}  "
            f"val_r per Mparam med={np.median(pr):.4f}"
        )

    print("\n" + "=" * 100)
    print("M  DID THE CONTENT LAND? -- share of PROPOSALS using what the Prix Fixe text names")
    print("=" * 100)
    hdr = list(MECHANISMS) + list(RECIPE_TARGETS)
    print("  " + "arm".ljust(9) + "  n  " + "  ".join(h[:11].rjust(11) for h in hdr))
    for arm in ARMS:
        ms = [m for c in cells if c["arm"] == arm for m in c["models"]]
        if not ms:
            continue
        cells_row = []
        for name, rx in MECHANISMS.items():
            hits = sum(bool(re.search(rx, m["text"], re.I)) for m in ms)
            cells_row.append(f"{hits / len(ms):11.2f}")
        for name, fn in RECIPE_TARGETS.items():
            hits = sum(bool(fn(m["train_config"])) for m in ms)
            cells_row.append(f"{hits / len(ms):11.2f}")
        print(f"  {arm:<9} {len(ms):>3}  " + "  ".join(cells_row))
    print(
        "\n  A null on P1/P2 with these columns MOVED is a real negative: the proposer read the\n"
        "  findings, wrote different architectures and different recipes, and it did not help.\n"
        "  A null with these columns FLAT means the prompt was not read, and says nothing about\n"
        "  domain knowledge."
    )
    return 1 if errs else 0


if __name__ == "__main__":
    raise SystemExit(main())
