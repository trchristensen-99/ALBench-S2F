"""Verify the y230/v240 V100 cells from their OWN artefacts, and -- the point of the wave --
test whether the raised cap actually bought EQUIVALENT TRAINING rather than equivalent
wall-clock.

"It ran" is not the check. The failure this wave is built to avoid is silent: a V100 cell
that trains fewer epochs under a nominally generous cap produces undertrained models that
read as worse ARCHITECTURES, in whichever arm drew the slow card. Nothing in the output says
so. So the decisive test below is not a flag comparison, it is the EPOCH DISTRIBUTION: if
80 V100-minutes really is 20 H100-minutes, the v240 models' epochs_trained and their
time_cap rate should sit inside the H100 spread. If they sit below it, the cap is still too
small and the cells are NOT comparable; if far above, the cap over-served and the cells
carry a compute advantage.

What it checks, and why each has burnt this project:
  * task == "yeast" on the cell AND on every model. Without --task yeast the loop loads human
    eval sets and reports plausible nonsense; that is what it did until Dec 24.
  * harness.AL_SHIFT_MAX == "0". The pinned snapshot's trainer defaults it to 10 and only
    honours the override inside `if args.wide:`, which a yeast run never enters, so the export
    in the sbatch is the only thing between these cells and +-10 bases of ZERO padding.
  * input_length == 150 and n_out == the validation column count (2/2 for Glu/Gly).
  * the GPU class EVERY model drew, and the cap EVERY model actually used -- the two facts the
    whole design rests on, read from the per-model meta, never from the launcher.
  * every OTHER argument identical to the H100 cells. model_max_min and budget_hours are
    SUPPOSED to differ (that is the compute match); anything else differing means the V100
    cells are a different design and are not poolable on any terms.

DENOMINATORS ARE PRINTED EVERYWHERE, and zero models is a FAILURE, not a pass. A verifier
that checked nothing and printed a confident OK is how this wave's predecessor reported 6
cells of 18 as a finished design.

    .venv/bin/python scratchpad/dec30/v240_verify.py [<out-root>]
"""

from __future__ import annotations

import collections
import glob
import json
import os
import statistics
import sys

ROOT = sys.argv[1] if len(sys.argv) > 1 else "/grid/koo/home/christen/nov25_extra/outputs"
NEW_DIR = os.path.join(ROOT, "y230v")
OLD_DIR = os.path.join(ROOT, "y230")

# What the V100 cells are SUPPOSED to differ in, and by how much. Everything else must match.
EXPECTED_CAP_MIN = 80.0
EXPECTED_BUDGET_H = 16.0
H100_CAP_MIN = 20.0
H100_BUDGET_H = 5.0
EXPECTED_CAP_S = EXPECTED_CAP_MIN * 60.0

# Compared as a SET against the H100 cells. model_max_min/budget_hours are excluded because
# they are the compute match; D/rounds/per_round/max_params/task define the design itself.
HELD_FIXED = ("D", "rounds", "per_round", "max_params", "task", "seq_len", "n_out", "label_source")

fail: list[str] = []
warn: list[str] = []


def load(p):
    try:
        with open(p) as fh:
            return json.load(fh)
    except Exception as e:
        return {"__err__": f"{type(e).__name__}: {e}"}


def cell_dirs(d):
    return sorted(x for x in glob.glob(os.path.join(d, "*")) if os.path.isdir(x))


def gpu_class(name: str) -> str:
    g = (name or "").lower()
    if "h100" in g:
        return "h100"
    if "v100" in g:
        return "v100"
    return "UNKNOWN(%s)" % (name or "none",)


def collect(d):
    """-> {cell: (config, [metas])}. Missing config is recorded, not skipped."""
    out = {}
    for cd in cell_dirs(d):
        cell = os.path.basename(cd)
        cfg = (
            load(os.path.join(cd, "config.json"))
            if os.path.exists(os.path.join(cd, "config.json"))
            else {"__err__": "no config.json"}
        )
        metas = []
        for f in sorted(glob.glob(os.path.join(cd, "*_meta.json"))):
            m = load(f)
            if "__err__" in m:
                fail.append(f"unreadable meta {f}: {m['__err__']}")
                continue
            metas.append(m)
        out[cell] = (cfg, metas)
    return out


print("=" * 80)
print("y230 / v240 -- V100 cells, compute-matched cap. Verified from artefacts.")
print("=" * 80)
print(f"new (V100) root: {NEW_DIR}")
print(f"old (H100) root: {OLD_DIR}")
print()

if not os.path.isdir(NEW_DIR):
    print(f"FAIL: {NEW_DIR} does not exist -- nothing to verify")
    sys.exit(1)

new = collect(NEW_DIR)
old = collect(OLD_DIR)

n_cells = len(new)
n_models = sum(len(m) for _, m in new.values())
print(f"DENOMINATOR: {n_cells} v240 cell dir(s), {n_models} model(s) total.")
print(
    f"             {len(old)} H100 cell dir(s), {sum(len(m) for _, m in old.values())} model(s), for comparison."
)
print()
if n_cells == 0:
    print("FAIL: zero v240 cells found. Nothing was checked. This is not a pass.")
    sys.exit(1)
if n_models == 0:
    print("FAIL: zero v240 models found across all cells. Nothing was checked.")
    print("      (If the wave only just started this is expected -- re-run later --")
    print("       but it is still not evidence that anything is correct.)")
    sys.exit(1)

# ---------------------------------------------------------------- per-cell table
print("-" * 80)
print("PER-CELL (every number below is read from that cell's own artefacts)")
print("-" * 80)
hdr = (
    f"{'cell':<22} {'n':>3} {'gpu':>6} {'cap_s':>7} {'cap_min':>7} {'bud_h':>6} "
    f"{'task':>6} {'inlen':>6} {'nout':>5} {'shift':>6} {'ep_med':>7} {'capped':>7}"
)
print(hdr)
print("-" * len(hdr))

new_eps: list[int] = []
new_capped = 0
new_stop: collections.Counter = collections.Counter()
for cell, (cfg, metas) in sorted(new.items()):
    n = len(metas)
    if "__err__" in cfg:
        fail.append(f"{cell}: {cfg['__err__']}")
        print(f"{cell:<22} {n:>3}   ** {cfg['__err__']} **")
        continue
    a = cfg.get("args", {})
    gset = sorted({gpu_class(m.get("gpu")) for m in metas}) or ["(none)"]
    caps = sorted({m.get("time_cap_s") for m in metas}, key=str) or ["(none)"]
    ilen = sorted({m.get("input_length") for m in metas}, key=str) or ["(none)"]
    nout = sorted({m.get("n_out") for m in metas}, key=str) or ["(none)"]
    tsk = sorted({m.get("task") for m in metas}, key=str) or ["(none)"]
    shifts = sorted({(m.get("harness") or {}).get("AL_SHIFT_MAX") for m in metas}, key=str) or [
        "(none)"
    ]
    eps = [m["epochs_trained"] for m in metas if m.get("epochs_trained") is not None]
    capped = sum(1 for m in metas if m.get("stop_reason") == "time_cap")
    for m in metas:
        new_stop[m.get("stop_reason", "MISSING")] += 1
    new_eps.extend(eps)
    new_capped += capped
    print(
        f"{cell:<22} {n:>3} {'/'.join(gset)[:6]:>6} {'/'.join(str(c) for c in caps)[:7]:>7} "
        f"{str(a.get('model_max_min')):>7} {str(a.get('budget_hours')):>6} "
        f"{'/'.join(str(t) for t in tsk)[:6]:>6} {'/'.join(str(i) for i in ilen)[:6]:>6} "
        f"{'/'.join(str(i) for i in nout)[:5]:>5} {'/'.join(str(s) for s in shifts)[:6]:>6} "
        f"{(statistics.median(eps) if eps else '-')!s:>7} {f'{capped}/{n}':>7}"
    )

    # ---- the checks, each naming the cell so a failure is actionable
    #
    # A cell with no models yet is a WARNING, not five failures. The per-model checks below
    # read sets that are empty for such a cell, and an empty set trivially "differs" from
    # every expected value -- which turned a mid-flight wave into 20 confident FAILs that
    # said nothing. The cell-level args ARE still checked, because config.json exists from
    # the first second and is where a mis-specified cap would show.
    if n == 0:
        warn.append(f"{cell}: 0 models yet (cell still running; per-model checks deferred)")
    if a.get("task") != "yeast":
        fail.append(f"{cell}: config task={a.get('task')!r}, expected 'yeast'")
    for m in metas:
        if m.get("task") != "yeast":
            fail.append(f"{cell}/{m.get('model_id')}: meta task={m.get('task')!r}")
    if a.get("model_max_min") != EXPECTED_CAP_MIN:
        fail.append(f"{cell}: model_max_min={a.get('model_max_min')}, expected {EXPECTED_CAP_MIN}")
    if a.get("budget_hours") != EXPECTED_BUDGET_H:
        fail.append(f"{cell}: budget_hours={a.get('budget_hours')}, expected {EXPECTED_BUDGET_H}")
    if n and set(gset) - {"v100"}:
        fail.append(
            f"{cell}: ran on {gset} -- the {EXPECTED_CAP_MIN:.0f}min cap is sized for V100 ONLY"
        )
    bad_cap = {c for c in caps if c != EXPECTED_CAP_S} if n else set()
    if bad_cap:
        fail.append(f"{cell}: time_cap_s={bad_cap}, expected {EXPECTED_CAP_S}")
    if n and set(str(s) for s in shifts) - {"0"}:
        fail.append(
            f"{cell}: AL_SHIFT_MAX={shifts}, expected '0' (else +-10 bases of ZERO padding)"
        )
    if n and set(str(i) for i in ilen) - {"150"}:
        fail.append(f"{cell}: input_length={ilen}, expected 150 (yeast standard)")
    if n and set(str(i) for i in nout) - {"2"}:
        fail.append(f"{cell}: n_out={nout}, expected 2 (Glu/Gly)")
    for m in metas:
        vpc = m.get("val_pearson_per_col")
        if vpc is not None and len(vpc) != 2:
            fail.append(f"{cell}/{m.get('model_id')}: {len(vpc)} val columns, expected 2")

    # group stamp
    gp = os.path.join(NEW_DIR, cell, "v240_group.json")
    if not os.path.exists(gp):
        fail.append(f"{cell}: no v240_group.json -- the cap/class intent is not stamped")
    else:
        g = load(gp)
        if "__err__" in g:
            fail.append(f"{cell}: v240_group.json unreadable: {g['__err__']}")
        elif g.get("model_max_min") != EXPECTED_CAP_MIN or g.get("gpu_class_pinned") != "v100":
            fail.append(f"{cell}: v240_group.json disagrees with the design it stamps")

# ---------------------------------------------------------------- held-fixed vs H100
print()
print("-" * 80)
print("HELD FIXED vs the H100 cells (model_max_min/budget_hours are SUPPOSED to differ)")
print("-" * 80)
old_vals = collections.defaultdict(set)
for cell, (cfg, _) in old.items():
    if "__err__" in cfg:
        continue
    for k in HELD_FIXED:
        old_vals[k].add(json.dumps(cfg.get("args", {}).get(k)))
new_vals = collections.defaultdict(set)
for cell, (cfg, _) in new.items():
    if "__err__" in cfg:
        continue
    for k in HELD_FIXED:
        new_vals[k].add(json.dumps(cfg.get("args", {}).get(k)))
print(f"{'field':<16} {'H100 cells':<28} {'V100 cells':<28} ok")
for k in HELD_FIXED:
    o = ",".join(sorted(old_vals[k])) or "-"
    nv = ",".join(sorted(new_vals[k])) or "-"
    ok = (old_vals[k] == new_vals[k]) and bool(new_vals[k])
    print(f"{k:<16} {o[:28]:<28} {nv[:28]:<28} {'OK' if ok else 'MISMATCH'}")
    if not ok:
        fail.append(f"held-fixed field {k!r} differs: H100={o} V100={nv}")

# proposer model: the readout refuses a pool whose cells did not share one
old_llm = {c[0].get("LLM_MODEL") for c in old.values() if "__err__" not in c[0]}
new_llm = {c[0].get("LLM_MODEL") for c in new.values() if "__err__" not in c[0]}
print(
    f"{'LLM_MODEL':<16} {str(sorted(old_llm))[:28]:<28} {str(sorted(new_llm))[:28]:<28} "
    f"{'OK' if old_llm == new_llm and new_llm else 'MISMATCH'}"
)
if not (old_llm == new_llm and new_llm):
    fail.append(f"LLM_MODEL differs: H100={sorted(old_llm)} V100={sorted(new_llm)}")

# ---------------------------------------------------------------- the decisive test
print()
print("=" * 80)
print("DID THE RAISED CAP BUY EQUIVALENT TRAINING? (epochs, not flags)")
print("=" * 80)
old_eps, old_capped, old_n = [], 0, 0
for cell, (_, metas) in old.items():
    for m in metas:
        old_n += 1
        if m.get("epochs_trained") is not None:
            old_eps.append(m["epochs_trained"])
        if m.get("stop_reason") == "time_cap":
            old_capped += 1


def desc(xs):
    if not xs:
        return "n=0"
    s = sorted(xs)
    return (
        f"n={len(s)} median={statistics.median(s):.0f} "
        f"mean={statistics.mean(s):.1f} p25={s[len(s) // 4]:.0f} p75={s[3 * len(s) // 4]:.0f}"
    )


print(
    f"  H100 (cap {H100_CAP_MIN:.0f}min, budget {H100_BUDGET_H}h)  epochs_trained: {desc(old_eps)}"
)
print(
    f"  V100 (cap {EXPECTED_CAP_MIN:.0f}min, budget {EXPECTED_BUDGET_H}h)  epochs_trained: {desc(new_eps)}"
)
print()
print(
    f"  hit the cap:  H100 {old_capped}/{old_n} ({100.0 * old_capped / old_n:.0f}%)"
    if old_n
    else "  hit the cap: H100 n=0"
)
print(
    f"                V100 {new_capped}/{n_models} ({100.0 * new_capped / n_models:.0f}%)"
    if n_models
    else ""
)
print(f"  V100 stop_reason tally ({n_models} models): {dict(new_stop)}")
print()

# The epochs of models that hit the CAP are the sharp statistic. A model that early-stopped
# converged and tells us nothing about whether the cap was big enough -- it would have
# stopped at the same epoch on either class. Only a capped model was cut off BY the cap, so
# comparing capped-model epochs across classes is what says whether 80 V100-minutes buys the
# same training depth as 20 H100-minutes.
old_cap_eps = [
    m["epochs_trained"]
    for _, ms in old.values()
    for m in ms
    if m.get("stop_reason") == "time_cap" and m.get("epochs_trained") is not None
]
new_cap_eps = [
    m["epochs_trained"]
    for _, ms in new.values()
    for m in ms
    if m.get("stop_reason") == "time_cap" and m.get("epochs_trained") is not None
]
print(f"  epochs among CAPPED models only -- H100: {desc(old_cap_eps)}")
print(f"                                    V100: {desc(new_cap_eps)}")
print()

# Gated on sample size. With a handful of models the median is noise, and a verdict drawn
# from it is worse than no verdict: the first run of this script called a wave undertrained
# off two early-stopped models, neither of which had touched the cap.
MIN_FOR_VERDICT = 20
if n_models < MIN_FOR_VERDICT:
    print(
        f"  VERDICT DEFERRED: {n_models} V100 model(s) so far, need >= {MIN_FOR_VERDICT}.\n"
        f"  (Of those, {new_capped} hit the cap. Until some do, there is nothing to compare:\n"
        f"   an early-stopped model would have stopped at that epoch on either class.)"
    )
    warn.append(
        f"epoch-match verdict deferred: only {n_models} V100 models (need {MIN_FOR_VERDICT})"
    )
elif new_cap_eps and old_cap_eps:
    ratio = statistics.median(new_cap_eps) / statistics.median(old_cap_eps)
    print(f"  median CAPPED-model epoch ratio V100/H100 = {ratio:.2f}")
    print("  Read it like this:")
    print("    ~1.0  the cap is compute-matched; the cells are comparable on training depth.")
    print("    <0.8  STILL UNDERTRAINED -- the 80min cap is too small; these cells are NOT")
    print("          comparable with the H100 cells and must not be pooled.")
    print("    >1.3  OVER-SERVED -- V100 cells trained deeper than any H100 cell could;")
    print("          pooling would hand their arms a compute advantage.")
    if ratio < 0.8:
        fail.append(
            f"capped-model epoch ratio {ratio:.2f} < 0.8 -- V100 cells undertrained, do NOT pool"
        )
    elif ratio > 1.3:
        warn.append(
            f"capped-model epoch ratio {ratio:.2f} > 1.3 -- over-served; report split, not pooled"
        )
else:
    print(
        f"  No V100 model has hit the {EXPECTED_CAP_MIN:.0f}min cap across {n_models} models"
        f" (H100 capped {old_capped}/{old_n}).\n"
        "  That is the GOOD outcome, not a missing measurement: it means the raised cap stopped\n"
        "  binding altogether, so no V100 model was truncated by it."
    )

# ---------------------------------------------------------------- arms
print()
print("-" * 80)
print("ARM COUNTS (base was the thin, low comparator this wave is meant to thicken)")
print("-" * 80)


def arm_of(c):
    import re

    return re.sub(r"^y230v?_", "", re.sub(r"_r\d+$", "", c))


print(
    f"{'arm':<10} {'H100 cells':>10} {'H100 mdl/cell':>14} {'V100 cells':>11} {'V100 mdl/cell':>14}"
)
arms = sorted({arm_of(c) for c in list(old) + list(new)})
for arm in arms:
    oc = [len(m) for c, (_, m) in old.items() if arm_of(c) == arm]
    nc = [len(m) for c, (_, m) in new.items() if arm_of(c) == arm]
    print(
        f"{arm:<10} {len(oc):>10} {(sum(oc) / len(oc) if oc else 0):>14.1f} "
        f"{len(nc):>11} {(sum(nc) / len(nc) if nc else 0):>14.1f}"
    )

# ---------------------------------------------------------------- verdict
print()
print("=" * 80)
print(
    f"CHECKED: {n_cells} cells / {n_models} models.  FAILURES: {len(fail)}  WARNINGS: {len(warn)}"
)
print("=" * 80)
for w in warn:
    print(f"  WARN: {w}")
for f_ in fail:
    print(f"  FAIL: {f_}")
if not fail:
    print(f"  OK -- all {n_models} models across {n_cells} cells passed every check above.")
sys.exit(1 if fail else 0)
