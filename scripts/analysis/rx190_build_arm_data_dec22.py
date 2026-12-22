"""Build a +100k arm's training file: the 639k measured Gosai base plus one acquired batch.

WHY a separate builder rather than a flag on the trainer: the thing being compared is the
TRAINING CORPUS, so the corpus has to be a named artefact with its own provenance. Every arm
file stamps which reservoir, which acquisition rule, which replicate draw and which
calibration it was built from, because a cache whose provenance is unknowable has burnt this
project before.

Two things here are not cosmetic.

LABEL SCALE. The 639k base rows carry the REAL measured Gosai log2FC in three cells. An
acquired sequence has never been measured, so its label is the oracle_v3 ensemble prediction,
which lives on a different scale (the oracle-vs-real offset is +0.053 to +0.060 in r, and the
regression of one on the other is not the identity). Appending the two columns raw would
train the K562 head on a mixture of two scales. mc180_data carries `test_oracle_k562` and
`test_y[:, 0]` for the SAME 30,659 chr7/13 rows, which is exactly the paired sample needed to
fit oracle -> real, so the map is measured here and applied, not assumed. The fit is written
into the artefact.

MISSING CELLS. oracle_v3 predicts K562 only. There is an oracle_v3_hepg2 but the al160
selections were never scored with it, and there is no SK-N-SH oracle at all. So an acquired
row supervises the K562 head and nothing else: its HepG2 and SK-N-SH labels are NaN and the
trainer masks them. This is a real limitation of the preliminary run and it is recorded in
the artefact rather than hidden by filling in a plausible number.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

CELLS = ("K562", "HepG2", "SKNSH")


def fit_oracle_to_real(oracle: np.ndarray, real: np.ndarray) -> dict:
    """Least-squares oracle -> real on the paired chr7/13 rows both label sources cover."""
    m = np.isfinite(oracle) & np.isfinite(real)
    if m.sum() < 1000:
        raise SystemExit(f"only {int(m.sum())} paired rows to calibrate on; refusing to guess")
    x, y = np.asarray(oracle[m], np.float64), np.asarray(real[m], np.float64)
    slope, intercept = np.polyfit(x, y, 1)
    pred = slope * x + intercept
    return {
        "n_paired": int(m.sum()),
        "slope": float(slope),
        "intercept": float(intercept),
        "pearson_r": float(np.corrcoef(x, y)[0, 1]),
        "oracle_mean": float(x.mean()),
        "oracle_sd": float(x.std()),
        "real_mean": float(y.mean()),
        "real_sd": float(y.std()),
        "resid_sd": float((y - pred).std()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="mc180_data.npz")
    ap.add_argument("--sel", required=True, help="a labelled selection npz (sel_*/lab_* schema)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_add", type=int, default=100_000)
    ap.add_argument("--reservoir", required=True)
    ap.add_argument("--rule", required=True)
    ap.add_argument("--rep", type=int, required=True)
    ap.add_argument(
        "--take",
        default="tail",
        choices=("tail", "all"),
        help="'tail' takes the last n_add rows, which is where run_al appends its selection",
    )
    ap.add_argument(
        "--no_calibrate",
        action="store_true",
        help="append the oracle column unmapped (for the scale-sensitivity control)",
    )
    a = ap.parse_args()

    t0 = time.time()
    z = np.load(a.base, allow_pickle=True)
    cells = [str(c) for c in z["cells"]]
    if cells != list(CELLS):
        raise SystemExit(f"base cell order {cells}, expected {list(CELLS)}")

    s = np.load(a.sel, allow_pickle=True)
    if "oracle_labels" not in s.files:
        raise SystemExit(f"{a.sel} has no oracle_labels; it is not a labelled selection")
    sel_seqs = np.asarray(s["sequences"], dtype=object)
    sel_y = np.asarray(s["oracle_labels"], np.float64)
    if len(sel_seqs) != len(sel_y):
        raise SystemExit("selection sequences and labels differ in length")

    # run_al writes <seed pool> ++ <selected>, so the acquired batch is the tail. Taking the
    # head instead would train on the seed pool and call it an acquisition result.
    if a.take == "tail":
        if len(sel_seqs) < a.n_add:
            raise SystemExit(f"{a.sel} has {len(sel_seqs)} rows, fewer than n_add {a.n_add}")
        sel_seqs, sel_y = sel_seqs[-a.n_add :], sel_y[-a.n_add :]
    if "acq_selected" in s.files and int(s["acq_selected"]) != a.n_add:
        raise SystemExit(
            f"{a.sel} stamps acq_selected={int(s['acq_selected'])} but n_add is {a.n_add}"
        )
    if not np.isfinite(sel_y).all():
        raise SystemExit("acquired labels contain non-finite values")

    cal = fit_oracle_to_real(
        np.asarray(z["test_oracle_k562"], np.float64), np.asarray(z["test_y"], np.float64)[:, 0]
    )
    if a.no_calibrate:
        add_k562 = sel_y
        cal["applied"] = False
    else:
        add_k562 = cal["slope"] * sel_y + cal["intercept"]
        cal["applied"] = True
    print(
        f"calibration oracle->real K562: slope {cal['slope']:.4f} intercept "
        f"{cal['intercept']:+.4f} r {cal['pearson_r']:.4f} on {cal['n_paired']:,} paired rows"
        f"{'' if cal['applied'] else '   (NOT APPLIED)'}",
        flush=True,
    )

    tr_s = np.asarray(z["train_seqs"], dtype=object)
    tr_y = np.asarray(z["train_y"], np.float32)
    if not np.isfinite(tr_y).all():
        raise SystemExit("base training labels are not all finite; the base file is wrong")

    # Leakage check against the two held-out splits. A reservoir that regenerates a validation
    # or test sequence would inflate every number in the arm and nothing downstream would say so.
    add_set = set(map(str, sel_seqs))
    for split in ("val_seqs", "test_seqs", "testall_seqs"):
        hit = add_set & set(map(str, np.asarray(z[split], dtype=object)))
        if hit:
            raise SystemExit(f"{len(hit)} acquired sequences also appear in {split}")
    dup_vs_base = len(add_set & set(map(str, tr_s)))
    dup_within = a.n_add - len(add_set)

    add_y = np.full((len(sel_seqs), 3), np.nan, np.float32)
    add_y[:, 0] = add_k562  # oracle_v3 is K562-only: HepG2 and SKNSH stay NaN and get masked

    out_seqs = np.concatenate([tr_s, sel_seqs])
    out_y = np.concatenate([tr_y, add_y])
    n_base = len(tr_s)

    pack = {k: z[k] for k in z.files}
    pack["train_seqs"] = out_seqs
    pack["train_y"] = out_y
    pack["train_se"] = np.concatenate(
        [np.asarray(z["train_se"], np.float32), np.full((len(sel_seqs), 3), np.nan, np.float32)]
    )
    pack["train_chrom"] = np.concatenate(
        [
            np.asarray(z["train_chrom"], dtype=object),
            np.array(["acquired"] * len(sel_seqs), dtype=object),
        ]
    )
    pack["train_is_acquired"] = np.concatenate(
        [np.zeros(n_base, bool), np.ones(len(sel_seqs), bool)]
    )
    prov = {
        "script": "scripts/analysis/rx190_build_arm_data_dec22.py",
        "base": a.base,
        "n_base": n_base,
        "selection": a.sel,
        "n_add": int(len(sel_seqs)),
        "reservoir": a.reservoir,
        "rule": a.rule,
        "replicate": a.rep,
        "take": a.take,
        "calibration": cal,
        "acq_method_stamp": str(s["acq_method"]) if "acq_method" in s.files else None,
        "acq_from_stamp": str(s["acq_from"]) if "acq_from" in s.files else None,
        "oracle_id": str(s["oracle_id"]) if "oracle_id" in s.files else None,
        "added_label_cells": ["K562"],
        "masked_label_cells": ["HepG2", "SKNSH"],
        "duplicates_within_added": int(dup_within),
        "duplicates_added_vs_base": int(dup_vs_base),
        "added_label_mean_after_cal": float(np.mean(add_k562)),
        "added_label_sd_after_cal": float(np.std(add_k562)),
        "base_label_mean_K562": float(tr_y[:, 0].mean()),
        "base_label_sd_K562": float(tr_y[:, 0].std()),
        "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    pack["arm_provenance"] = np.array(json.dumps(prov))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out + ".tmp.npz", **pack)
    Path(a.out + ".tmp.npz").replace(a.out)
    json.dump(prov, open(a.out + ".provenance.json", "w"), indent=1)
    print(
        f"{a.out}: train {len(out_seqs):,} = {n_base:,} base + {len(sel_seqs):,} acquired; "
        f"dupes within added {dup_within:,}, added-vs-base {dup_vs_base:,}; "
        f"{time.time() - t0:.0f}s",
        flush=True,
    )
    print("DONE_RX190_BUILD", flush=True)


if __name__ == "__main__":
    main()
