"""Is the per-model wall-clock cap sufficient? Measure it from the runs we already have.

    python scripts/analysis/cap_audit.py <outputs-dir> [<outputs-dir> ...]

The constants in ``albench/core/time_budget.py`` come from this table and nowhere else;
re-run it and edit ``MINUTES_AT_REFERENCE_D`` there when the hardware or the harness
moves. Run it under sbatch -- never on a login node.

Reads every model meta on disk and reports, per (GPU class, D):
  sec/epoch, epochs actually trained, epochs requested, and -- for runs that stopped by
  patience rather than by the clock -- the epoch at which the best val was reached.
A cap is sufficient iff cap_min*60 >= sec_per_epoch * (epoch_of_best + patience).
"""

from __future__ import annotations

import glob
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np

ROOTS = [r for r in (sys.argv[1:] or [os.environ.get("ALBENCH_OUTPUTS", "outputs")]) if r]

#: The two harnesses spell the same three quantities differently, and until 2026-12-27 this
#: script knew only the human spellings. Pointed at the yeast metas the handoff tells a
#: collaborator to point it at (§3.2b), it matched nothing, printed "0 model metas" and exited
#: 0 -- a tool that cannot do its job reading as a tool that found nothing to do. The audit of
#: y230's 247 models returned zero rows for two independent reasons: the architecture loop
#: never stamps ``D``, and ``albench/yeast/harness.py`` writes ``epochs_run`` rather than
#: ``epochs_trained``. Both are read here now, and a zero-row run is an error rather than a
#: silent success.
EPOCH_KEYS = ("epochs_trained", "epochs_run")
SIZE_KEYS = ("D", "n_train")

#: Last resort for the training size: the architecture loop names its cells `..._d600000` but
#: has never stamped `D` into a model meta, so all 682 ar195 metas and all 247 y230 ones are
#: unreadable by size. The loop now stamps it, but that does nothing for what is already on
#: disk -- and what is on disk is the entire evidence base these constants are fitted from.
#: Recovering it from the directory name is explicitly a fallback: `size_source` records which
#: runs needed it, so a table built partly from parsed names can never pass as a table built
#: from stamped ones.
DIR_D = re.compile(r"_d(\d+)(?:_|$)")


def _first(m: dict, keys: tuple[str, ...]):
    for k in keys:
        v = m.get(k)
        if v is not None:
            return v
    return None


def _size_from_path(p: str):
    """`.../sz_w2x4_n2_d600000/r02_arch_02_meta.json` -> 600000, searching outward."""
    parts = os.path.normpath(p).split(os.sep)
    for part in reversed(parts[:-1]):
        m = DIR_D.search(part)
        if m:
            return int(m.group(1))
    return None


rows = []
skipped = defaultdict(int)
for root in ROOTS:
    for p in glob.glob(os.path.join(root, "*", "*_meta.json")) + glob.glob(
        os.path.join(root, "*", "*", "*_meta.json")
    ):
        try:
            m = json.load(open(p))
        except Exception:
            skipped["unreadable"] += 1
            continue
        if not isinstance(m, dict):
            skipped["not a dict"] += 1
            continue
        ep = _first(m, EPOCH_KEYS)
        sec = m.get("train_time_sec")
        D = _first(m, SIZE_KEYS)
        tc = m.get("train_config") or {}
        if ep is None:
            skipped["no " + "/".join(EPOCH_KEYS)] += 1
            continue
        if sec is None:
            skipped["no train_time_sec"] += 1
            continue
        size_source = "stamped"
        if D is None:
            D = _size_from_path(p)
            size_source = "parsed from the directory name"
        if D is None:
            skipped["no " + "/".join(SIZE_KEYS) + " and no _d<N> in the path"] += 1
            continue
        rows.append(
            {
                "D": int(D),
                "size_source": size_source,
                "ep": int(ep),
                "sec": float(sec),
                "req": tc.get("epochs", (m.get("hparams") or {}).get("epochs")),
                "gpu": str(m.get("gpu", "?")),
                "cap_hit": m.get("cap_hit"),
                "stop_reason": m.get("stop_reason"),
                "best_epoch": m.get("best_epoch"),
                "dir": os.path.basename(os.path.dirname(p)),
            }
        )
print(f"{len(rows):,} model metas with an epoch count, a wall time and a training size")
if skipped:
    print("skipped: " + ", ".join(f"{n:,} with {why}" for why, n in sorted(skipped.items())))
_parsed = sum(1 for r in rows if r["size_source"] != "stamped")
if _parsed:
    print(
        f"WARNING: {_parsed:,} of {len(rows):,} rows took their training size from the directory "
        "name because the meta does not stamp it. Those sizes are a filename convention, not a "
        "record of what was loaded."
    )
if not rows:
    # NOT exit 0. The constants in time_budget.py are edited from this table, so a run that
    # produced no table must not look like a run that produced an empty one.
    print(
        "\nNOTHING TO AUDIT. Every meta under these roots is missing one of the three fields\n"
        "above -- see the 'skipped' line for which. This is the failure mode the yeast handoff\n"
        "walked into: the human and yeast harnesses spell these differently, and a tool that\n"
        "silently matches nothing is indistinguishable from a cap that is fine.",
        file=sys.stderr,
    )
    sys.exit(2)


def gclass(g):
    g = g.upper()
    if "V100" in g:
        return "V100"
    if "1G.12GB" in g or "MIG" in g:
        return "MIG"
    if "H100" in g:
        return "H100"
    return "other"


by = defaultdict(list)
for r in rows:
    by[(gclass(r["gpu"]), r["D"])].append(r)

print(
    f"\n{'gpu':6s} {'D':>8s} {'n':>6s} {'sec/ep p50':>11s} {'sec/ep p90':>11s} {'ep p50':>7s} {'ep p90':>7s} {'req p50':>8s} {'%truncated':>11s} {'%unknown':>9s}"
)
for k in sorted(by, key=lambda x: (x[0], x[1])):
    rs = by[k]
    spe = np.array([r["sec"] / max(r["ep"], 1) for r in rs])
    eps = np.array([r["ep"] for r in rs])
    req = [r["req"] for r in rs if r["req"]]
    trunc = [r for r in rs if r["cap_hit"] is True or r["stop_reason"] == "time_cap"]
    unk = [r for r in rs if r["cap_hit"] is None and r.get("stop_reason") in (None, "unknown")]
    print(
        f"{k[0]:6s} {k[1]:8,d} {len(rs):6d} {np.median(spe):11.1f} {np.percentile(spe, 90):11.1f} "
        f"{np.median(eps):7.0f} {np.percentile(eps, 90):7.0f} {np.median(req) if req else float('nan'):8.0f} "
        f"{100 * len(trunc) / len(rs):10.1f}% {100 * len(unk) / len(rs):8.1f}%"
    )

# Where does the best val actually land, among runs that clearly were NOT truncated?
print("\nEpoch of best val among runs that stopped by patience (ep < requested, not cap-hit):")
for k in sorted(by, key=lambda x: (x[0], x[1])):
    rs = [r for r in by[k] if r["req"] and r["ep"] < r["req"] and r["cap_hit"] is not True]
    if len(rs) < 5:
        continue
    eps = np.array([r["ep"] for r in rs])
    spe = np.array([r["sec"] / max(r["ep"], 1) for r in rs])
    # needed minutes to let 90% of such runs finish
    need90 = np.percentile(eps, 90) * np.percentile(spe, 90) / 60
    print(
        f"  {k[0]:6s} D={k[1]:<8,d} n={len(rs):5d}  ep p50={np.median(eps):5.0f} p90={np.percentile(eps, 90):5.0f}  "
        f"sec/ep p90={np.percentile(spe, 90):7.1f}  -> cap needed for p90: {need90:7.1f} min"
    )
