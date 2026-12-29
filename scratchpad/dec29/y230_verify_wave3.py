"""Verify the y230 wave-3 cells from their OWN artefacts, and -- the point of the wave --
check that the new cells are POOLABLE with the 18 that already exist.

A replicate wave is worthless unless it is identical to what it replicates, and "the launcher
said so" is not evidence: six settings in this loop have been silently wrong while the
launcher printed the right thing, and wave 1 exited 0:0 while delivering a third of its cells.
So everything below is read from config.json and the per-model *_meta.json, and the old and
new cells are compared field by field rather than asserted to match.

What it checks, and why each one has burnt us:
  * task == "yeast" on the cell AND on every model. Without --task yeast the loop loads human
    eval sets and reports plausible nonsense; that is what it did until Dec 24.
  * input_length == 150 (the yeast standard) and n_out == the validation column count. A
    mismatch here is the two-condition Glu/Gly wiring coming undone.
  * harness.AL_SHIFT_MAX == "0". The pinned snapshot's trainer defaults AL_SHIFT_MAX to 10 and
    only honours it inside `if args.wide:`, which a yeast run never enters, so the export in
    the sbatch is the only thing standing between these cells and +-10 bases of ZERO padding.
    NOTE: `shift_max_used` is None in every one of the 247 existing models -- the pinned
    snapshot (66b8608) predates that field, and the repo fix that adds it is deliberately NOT
    pulled in, because the pin exists so the yeast label source and loss cannot move between
    cell 1 and cell 38. So the stamp to check on THIS wave is the harness tuple, and a
    shift_max_used that suddenly appeared would mean the pin had moved.
  * the training arguments and the proposer model, compared against the existing cells as a
    SET: the readout refuses a pool whose cells did not share a proposer model, and a cell
    that differs in D, rounds, per_round, max_params, model_max_min or budget_hours is not
    poolable with the rest.
  * the GPU class every model drew. --model_max_min 20 is a FLAT cap, defensible only because
    every cell sits at the same D on the same class; a V100 model would get 20 minutes of a
    ~3x slower card and train a different number of epochs under the same nominal cap.
  * models per cell and per arm, which is the quantity this wave exists to buy, and the arm's
    cell-count -- reported beside the OLD counts so the gain is visible rather than claimed.

    .venv/bin/python scratchpad/dec29/y230_verify_wave3.py [<out-root>/y230]
"""

from __future__ import annotations

import collections
import glob
import json
import os
import sys

ROOT = sys.argv[1] if len(sys.argv) > 1 else "/grid/koo/home/christen/nov25_extra/outputs/y230"

# The 18 cells that existed before this wave. Named explicitly, not inferred from a timestamp:
# the whole question is whether what is NEW matches what is OLD, and a mtime-based split would
# silently reclassify a resumed old cell as new.
OLD = {
    "y230_base_r1",
    "y230_base_r2",
    "y230_base_r3",
    "y230_base_r4",
    "y230_prixfixe_r1",
    "y230_prixfixe_r2",
    "y230_prixfixe_r3",
    "y230_prixfixe_r4",
    "y230_placebo_r1",
    "y230_placebo_r2",
    "y230_placebo_r3",
    "y230_placebo_r4",
    "y230_elites_r1",
    "y230_elites_r2",
    "y230_elites_r3",
    "y230_framing_r1",
    "y230_framing_r2",
    "y230_framing_r3",
}
ARG_KEYS = ("task", "D", "rounds", "per_round", "max_params", "model_max_min", "budget_hours")

problems: list[str] = []


def arm_of(name: str) -> str:
    return name.split("_")[1] if name.count("_") >= 2 else "?"


cells = []
for cfg_path in sorted(glob.glob(os.path.join(ROOT, "*", "config.json"))):
    d = os.path.dirname(cfg_path)
    name = os.path.basename(d)
    try:
        cfg = json.load(open(cfg_path))
    except Exception as exc:  # a half-written config is itself the finding
        problems.append(f"{name}: config.json unreadable ({exc})")
        continue

    vcols = None
    try:
        import numpy as np

        with np.load(os.path.join(d, "labels.npz")) as z:
            key = "val" if "val" in z.files else ("y_val" if "y_val" in z.files else z.files[0])
            arr = z[key]
            vcols = int(arr.shape[1]) if arr.ndim > 1 else 1
    except Exception:
        pass

    models = []
    for mp in sorted(glob.glob(os.path.join(d, "r*_arch_*_meta.json"))):
        try:
            models.append(json.load(open(mp)))
        except Exception as exc:
            problems.append(f"{name}/{os.path.basename(mp)}: unreadable ({exc})")
    cells.append(
        {
            "name": name,
            "dir": d,
            "cfg": cfg,
            "models": models,
            "vcols": vcols,
            "new": name not in OLD,
            "arm": arm_of(name),
        }
    )

new_cells = [c for c in cells if c["new"]]
old_cells = [c for c in cells if not c["new"]]
print(f"cells on disk: {len(cells)}  ({len(old_cells)} pre-wave-3, {len(new_cells)} new)")
if not new_cells:
    print("no new cells yet -- the wave has not produced artefacts; nothing to verify")

# ---------------------------------------------------------------- poolability
print("\n== poolability: do the new cells match the old ones where it counts ==")


def argset(cs):
    return {tuple(c["cfg"].get("args", {}).get(k) for k in ARG_KEYS) for c in cs}


def modelset(cs):
    return {str(c["cfg"].get("LLM_MODEL")) for c in cs}


old_args, new_args = argset(old_cells), argset(new_cells)
print(f"  args{ARG_KEYS}")
for a in sorted(old_args, key=str):
    print(f"    old: {a}")
for a in sorted(new_args, key=str):
    print(f"    new: {a}")
if new_cells and new_args != old_args:
    problems.append(
        f"new cells' training args {new_args} != existing cells' {old_args} -- NOT poolable"
    )
print(
    f"  LLM_MODEL  old={sorted(old_models := modelset(old_cells))}  new={sorted(modelset(new_cells))}"
)
if new_cells and modelset(new_cells) - old_models:
    problems.append(
        "new cells used a proposer model the existing cells did not; the readout refuses a mixed pool"
    )

# ------------------------------------------------------------------- stamps
print("\n== per-model stamps (new cells) ==")
gpu_by_cell: dict[str, collections.Counter] = {}
for c in new_cells:
    gpus = collections.Counter()
    for m in c["models"]:
        mid = m.get("model_id", "?")
        if m.get("task") != "yeast":
            problems.append(
                f"{c['name']}/{mid}: task={m.get('task')!r} -- scored on HUMAN eval sets"
            )
        if m.get("input_length") != 150:
            problems.append(
                f"{c['name']}/{mid}: input_length={m.get('input_length')} (yeast standard is 150)"
            )
        if c["vcols"] is not None and m.get("n_out") != c["vcols"]:
            problems.append(
                f"{c['name']}/{mid}: n_out={m.get('n_out')} vs {c['vcols']} validation columns"
            )
        h = m.get("harness") or {}
        if str(h.get("AL_SHIFT_MAX")) != "0":
            problems.append(
                f"{c['name']}/{mid}: harness AL_SHIFT_MAX={h.get('AL_SHIFT_MAX')!r} -- "
                "the pinned trainer pads with ZEROS unless this is '0'"
            )
        if h.get("AL_RC_MODE") != "aug":
            problems.append(f"{c['name']}/{mid}: AL_RC_MODE={h.get('AL_RC_MODE')!r}")
        if m.get("shift_max_used") is not None:
            problems.append(
                f"{c['name']}/{mid}: shift_max_used={m.get('shift_max_used')!r} is PRESENT -- "
                "the 247 pinned models all have None, so the pin has moved"
            )
        g = str(m.get("gpu", "?"))
        gpus["V100" if "V100" in g.upper() else ("H100" if "H100" in g.upper() else g)] += 1
    gpu_by_cell[c["name"]] = gpus
    if c["cfg"].get("args", {}).get("task") != "yeast":
        problems.append(f"{c['name']}: config task != yeast")
    if c["cfg"].get("AL_ARCH_CONTEXT", "none") not in ("none", None):
        problems.append(f"{c['name']}: AL_ARCH_CONTEXT={c['cfg'].get('AL_ARCH_CONTEXT')!r}")
    print(
        f"  {c['name']:<22} models={len(c['models']):>3}  gpu={dict(gpus)}  n_out/valcols="
        f"{(c['models'][0].get('n_out') if c['models'] else '?')}/{c['vcols']}"
    )

allg = collections.Counter()
for g in gpu_by_cell.values():
    allg.update(g)
if allg and set(allg) != {"H100"}:
    problems.append(
        f"new cells did not all run H100: {dict(allg)} -- --model_max_min 20 is a FLAT "
        "cap and only holds across arms if the GPU class is constant"
    )

# --------------------------------------------------------- what the wave bought
print("\n== cells and models per arm (the quantity this wave exists to buy) ==")
print(
    f"  {'arm':<10} {'cells old':>9} {'cells new':>9} {'cells tot':>9}   {'models/cell old':>16} {'models/cell new':>16}"
)
for arm in ("base", "prixfixe", "placebo", "elites", "framing"):
    o = [len(c["models"]) for c in old_cells if c["arm"] == arm]
    n = [len(c["models"]) for c in new_cells if c["arm"] == arm]
    om = f"{sum(o) / len(o):.1f}" if o else "-"
    nm = f"{sum(n) / len(n):.1f}" if n else "-"
    print(f"  {arm:<10} {len(o):>9} {len(n):>9} {len(o) + len(n):>9}   {om:>16} {nm:>16}")
print("  base is the comparator in all four between-arm contrasts, and cell-best is a MAX over")
print("  the cell's models -- so base's models/cell must come up to the other arms' or P1 keeps")
print("  its bias toward a positive result.")

print("\n" + "=" * 90)
if problems:
    print(f"PROBLEMS ({len(problems)}):")
    for p in problems:
        print("  - " + p)
    sys.exit(1)

# SAY WHAT WAS ACTUALLY CHECKED, not just that nothing failed. Every per-model check above --
# task, input_length, n_out, the AL_SHIFT_MAX stamp, AL_RC_MODE, shift_max_used, the GPU class
# -- iterates over the cell's models, so with zero models finished they all pass by having
# nothing to look at. The first run of this script did exactly that: three new cells, no models
# yet, and it printed a confident OK. That is the same shape as the cap audit that matched 0 of
# 682 metas, printed "0 model metas" and exited 0, and as wave 1 exiting 0:0 having delivered a
# third of its cells. A clean report with an empty denominator is not evidence.
n_checked = sum(len(c["models"]) for c in new_cells)
if n_checked == 0:
    print(f"INCONCLUSIVE: {len(new_cells)} new cell(s) exist but NO model has finished yet, so")
    print("    every per-model check (task, input_length, n_out, AL_SHIFT_MAX, AL_RC_MODE,")
    print("    shift_max_used, GPU class) passed over an empty set and proves nothing.")
    print("    What IS established: the cells' training arguments and proposer model match the")
    print("    18 existing cells, so they are poolable by configuration. Re-run once models land.")
    sys.exit(0)
print(f"OK: {n_checked} model(s) across {len(new_cells)} new cell(s) checked, and every one")
print("    matches the 18 existing cells on task, input standard (150 bp), the AL_SHIFT_MAX='0'")
print("    stamp, output width vs validation columns, proposer model, training arguments and")
print("    GPU class.")
