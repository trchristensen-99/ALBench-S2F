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
import hashlib
import json
import time
from pathlib import Path

import numpy as np

CELLS = ("K562", "HepG2", "SKNSH")


def fit_oracle_to_real(oracle: np.ndarray, real: np.ndarray) -> dict:
    """Least-squares oracle -> real on the paired chr7/13 rows both label sources cover.

    The fit is IN SAMPLE for the oracle. ``mc180_data["test_oracle_k562"]`` is the 10-fold
    ensemble MEAN (``genomic_oracle.npz["oracle_mean"]``), and oracle_v3's folds are a random
    split of the Gosai library, so every chr7/13 row was in some fold's training set. The
    acquired sequences are not. A least-squares map also shrinks: the calibrated column has
    sd ``r * sd_real``, not ``sd_real``. Both push the same way -- the slope measured where
    the oracle is least attenuated is applied where it is most -- so the calibrated labels
    are, if anything, slightly compressed. ``pearson_r`` is stamped next to the slope so the
    size of that gap is readable: 0.974 here against this project's out-of-fold oracle
    ceiling of 0.950.
    """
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
        "fit_is_in_sample_for_the_oracle": True,
        "calibrated_sd_is_shrunk_to": float(abs(np.corrcoef(x, y)[0, 1]) * y.std()),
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
        choices=("tail", "all", "slice"),
        help="'tail' takes the last n_add rows, where run_al appends its selection; "
        "'slice' takes n_add rows from --offset, for disjoint subsample replicates",
    )
    ap.add_argument("--offset", type=int, default=0, help="first row when --take slice")
    ap.add_argument(
        "--no_calibrate",
        action="store_true",
        help="append the oracle column unmapped (for the scale-sensitivity control)",
    )
    ap.add_argument(
        "--max_dup_frac",
        type=float,
        default=0.02,
        help="refuse to build if more than this fraction of the acquired rows are already "
        "in the base. `genomic` draws from the same Gosai library as the base, so its whole "
        "batch can be duplicates: the arm then trains two conflicting targets on the same "
        "sequence (real log2FC in three cells, and an oracle K562 value with the other two "
        "NaN) and adds no new sequence at all. Pass --allow_base_duplicates to build it "
        "anyway, as a deliberate reweighting arm.",
    )
    ap.add_argument(
        "--allow_base_duplicates",
        action="store_true",
        help="build even when the acquired rows are already in the base (see --max_dup_frac)",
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
    elif a.take == "slice":
        # Disjoint windows of one parent selection. This is SUBSAMPLE variance, not pool
        # replicate variance: the draws share a parent selection, so they cannot show the
        # pool-to-pool term, which this project measures at about twice the seed term.
        if a.offset + a.n_add > len(sel_seqs):
            raise SystemExit(
                f"slice [{a.offset}, {a.offset + a.n_add}) runs past the {len(sel_seqs)} "
                f"rows in {a.sel}"
            )
        sel_seqs = sel_seqs[a.offset : a.offset + a.n_add]
        sel_y = sel_y[a.offset : a.offset + a.n_add]
    # The stamps are the only thing that can contradict the command line. When they are
    # absent the cross-check is not "passing", it is not happening -- say which, because a
    # guard that silently does nothing is how a mislabelled arm gets built. (They were
    # absent on every lab_* input until scripts/label_pool.py stopped dropping them.)
    if "acq_selected" in s.files and int(s["acq_selected"]) != a.n_add:
        raise SystemExit(
            f"{a.sel} stamps acq_selected={int(s['acq_selected'])} but n_add is {a.n_add}"
        )
    stamped_rule = str(s["acq_method"]) if "acq_method" in s.files else ""
    if stamped_rule and stamped_rule != a.rule:
        raise SystemExit(
            f"{a.sel} was produced by rule {stamped_rule!r} but this cell is being built "
            f"as {a.rule!r}; one of the two is wrong and the artefact cannot say which"
        )
    unstamped = [k for k in ("acq_method", "acq_from", "acq_selected") if k not in s.files]
    if unstamped:
        print(
            f"WARNING: {a.sel} carries no {unstamped}; the rule, the source pool and the "
            f"batch size rest on --rule/--sel alone and nothing cross-checks them",
            flush=True,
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
    dup_within = len(sel_seqs) - len(add_set)
    # A row that is already in the base is not an addition. It appends a SECOND, different
    # target for a sequence the corpus already carries: the base row holds the real measured
    # log2FC in three cells, the acquired copy holds a calibrated oracle K562 value with
    # HepG2 and SK-N-SH NaN. Measured on the pilot: every one of the 100,000 rows of each
    # `genomic` arm is such a duplicate, so that arm adds no sequence at all and is a
    # relabelling experiment wearing a reservoir's name.
    dup_frac = dup_vs_base / max(len(sel_seqs), 1)
    if dup_frac > a.max_dup_frac:
        msg = (
            f"{dup_vs_base:,} of {len(sel_seqs):,} acquired rows ({dup_frac:.1%}) are already "
            f"in the {len(tr_s):,}-row base, above --max_dup_frac {a.max_dup_frac:.1%}. This "
            "arm does not add data; it duplicates base rows with a second, disagreeing label."
        )
        if not a.allow_base_duplicates:
            raise SystemExit(msg + " Pass --allow_base_duplicates to build it deliberately.")
        print("WARNING: " + msg + " (--allow_base_duplicates)", flush=True)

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
        # The base's own stamp if it has one, and a fingerprint of its rows either way.
        # `--base` is a path, and a path is not an identity: the file it names can be
        # rebuilt under the same name, which is how this project came to train on a
        # corpus whose labels predated its oracle by four months. Two arms that disagree
        # here were not built on the same corpus, whatever their paths say.
        "base_provenance": (json.loads(str(z["provenance"])) if "provenance" in z.files else None),
        "base_fingerprint": hashlib.sha256("\n".join(map(str, tr_s)).encode()).hexdigest()[:16],
        "base_label_fingerprint": hashlib.sha256(np.ascontiguousarray(tr_y)).hexdigest()[:16],
        "selection": a.sel,
        "n_add": int(len(sel_seqs)),
        "reservoir": a.reservoir,
        "rule": a.rule,
        "replicate": a.rep,
        "take": a.take,
        "slice_offset": a.offset if a.take == "slice" else None,
        "replicate_kind": "subsample of one parent selection"
        if a.take == "slice"
        else "whole selection",
        "calibration": cal,
        "acq_method_stamp": str(s["acq_method"]) if "acq_method" in s.files else None,
        "acq_from_stamp": str(s["acq_from"]) if "acq_from" in s.files else None,
        "oracle_id": str(s["oracle_id"]) if "oracle_id" in s.files else None,
        "added_label_cells": ["K562"],
        "masked_label_cells": ["HepG2", "SKNSH"],
        "duplicates_within_added": int(dup_within),
        "duplicates_added_vs_base": int(dup_vs_base),
        "duplicate_fraction_vs_base": round(float(dup_frac), 6),
        "allow_base_duplicates": bool(a.allow_base_duplicates),
        "acq_stamps_present": sorted(
            k for k in ("acq_method", "acq_from", "acq_seed", "acq_selected") if k in s.files
        ),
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
