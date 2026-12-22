"""Promote the three-condition validation set to the canonical path, but only if it leaves the
two conditions already in use untouched.

Every multi-condition run in flight selects its models on CACHE/chr_val_ref_only.multicell.npz.
Replacing that file is therefore a change to a live artefact, and the only safe version of it
is one that is provably additive: the re-labelled K562 and HepG2 columns must be identical to
the ones on disk, and diff_label -- which label_pool_multicell writes only when exactly K562
and HepG2 are asked for, so a three-cell run drops it -- must be carried over. Both are
checked here, the old file is kept as a dated backup, and the replacement is atomic.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

CACHE = Path("/grid/wsbs/home_norepl/christen/ALBench-S2F/outputs/chr_split_cache")
CANON = CACHE / "chr_val_ref_only.multicell.npz"
NEW = Path("/grid/koo/home/christen/nov25_extra/val3/chr_val_ref_only.multicell.npz")
TOL = 1e-6

old = np.load(CANON, allow_pickle=True)
new = np.load(NEW, allow_pickle=True)
o_seq = np.asarray([str(s) for s in old["sequences"]], dtype=object)
n_seq = np.asarray([str(s) for s in new["sequences"]], dtype=object)
assert len(o_seq) == len(n_seq) and (o_seq == n_seq).all(), "the two files are not the same rows"

report = {}
fatal = []
for c in ("k562", "hepg2"):
    for suf in ("label", "ens", "std"):
        k = f"{c}_{suf}"
        if k not in old.files or k not in new.files:
            continue
        a, b = np.asarray(old[k], np.float64), np.asarray(new[k], np.float64)
        f = np.isfinite(a) & np.isfinite(b)
        d = float(np.abs(a[f] - b[f]).max()) if f.any() else float("nan")
        report[k] = {"max_abs_diff": d, "n_compared": int(f.sum())}
        if not (d <= TOL):
            fatal.append(f"{k} moved by {d:.3e} (> {TOL:.0e})")
    s = f"{c}_source"
    if s in old.files and s in new.files:
        n_ch = int((np.asarray(old[s]) != np.asarray(new[s])).sum())
        report[s] = {"rows_rerouted": n_ch}
        if n_ch:
            fatal.append(f"{s}: {n_ch} rows routed to a different fold")
assert "sknsh_label" in new.files, "the new file has no sknsh_label -- nothing to promote"
v = np.asarray(new["sknsh_label"], np.float64)
report["sknsh_label"] = {
    "mean": float(np.nanmean(v)),
    "sd": float(np.nanstd(v)),
    "finite_frac": float(np.isfinite(v).mean()),
}
for a_, b_ in (("k562", "hepg2"), ("k562", "sknsh"), ("hepg2", "sknsh")):
    x, y = np.asarray(new[f"{a_}_label"], np.float64), np.asarray(new[f"{b_}_label"], np.float64)
    f = np.isfinite(x) & np.isfinite(y)
    report[f"r_{a_}_{b_}"] = float(np.corrcoef(x[f], y[f])[0, 1])
print(json.dumps(report, indent=2))
if fatal:
    sys.exit("REFUSING to promote: " + "; ".join(fatal))

out = {k: np.asarray(new[k]) for k in new.files if k != "provenance"}
for k in ("diff_label", "diff_ens", "real_labels", "oracle_labels"):
    if k not in out and k in old.files:  # dropped by the three-cell run; carry it over
        out[k] = np.asarray(old[k])
        print(f"carried {k} over from the two-cell file")
out["provenance"] = np.asarray(
    json.dumps(
        {
            "script": "scratchpad/dec22/ar190_val3_merge.py",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "host": socket.gethostname(),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "why": "add SK-N-SH so a three-condition training pool can be validated; K562 and HepG2 "
            "verified unchanged to 1e-6 so runs in flight select on the same numbers",
            "checks": report,
            "replaces": json.loads(str(old["provenance"])) if "provenance" in old.files else None,
            "three_cell_run": json.loads(str(new["provenance"]))
            if "provenance" in new.files
            else None,
        }
    )
)

stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
backup = CANON.with_name(f"chr_val_ref_only.multicell.bak_{stamp}.npz")
shutil.copy2(CANON, backup)
tmp = CANON.with_suffix(".npz.tmp")
np.savez_compressed(tmp, **out)
tmp.replace(CANON)
print(f"promoted; previous file kept at {backup}")
