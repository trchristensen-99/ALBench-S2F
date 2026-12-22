"""Attach the three measured Gosai cell types to the chr-split train/val/test rows (arm mc180).

WHY: every MPRA-LegNet number in this study is single-cell and scored against oracle_v3
ensemble labels, while CAMEO's Gosai numbers are three-cell Pearson r against the REAL
measured log2FC. The measured oracle-vs-real offset is +0.053 to +0.060, so the two cannot
sit in one column. This prepares the only thing that removes the ambiguity: the same
chromosome split, labelled with the actual measurement in K562, HepG2 and SK-N-SH.

The join is on the exact 200-bp sequence string, so it either works or it does not; the
rate is printed and written into the artefact rather than assumed, because a quiet 60%
join would train on a biased third of the library and still look plausible.

Gosai's own analysis discards an oligo whose replicate lfcSE exceeds 1 in any cell. That
filter is NOT applied here -- it is recorded as a mask so the same models can be scored
with and without it, since the reliability ceiling moves from 0.944 to 0.974 when it is.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

CELLS = ("K562", "HepG2", "SKNSH")
TEST_CHR = {"7", "13"}
VAL_CHR = {"19", "21", "X"}


def _norm_chr(v) -> str:
    s = str(v).strip()
    return s[3:] if s.lower().startswith("chr") else s


def load_table(path: Path):
    import pandas as pd

    cols = [
        "chr",
        "class",
        "sequence",
        *[f"{c}_log2FC" for c in CELLS],
        *[f"{c}_lfcSE" for c in CELLS],
    ]
    t = pd.read_csv(path, sep="\t", low_memory=False, usecols=cols)
    print(f"Table S2: {len(t):,} rows", flush=True)
    seq = t["sequence"].astype(str).str.upper()
    lens = seq.str.len()
    print(f"  sequence lengths: min {lens.min()} median {int(lens.median())} max {lens.max()}")
    dup = seq.duplicated(keep="first")
    print(
        f"  duplicate sequence strings: {int(dup.sum()):,} ({dup.mean():.4%}) -- first occurrence wins"
    )
    y = np.stack([t[f"{c}_log2FC"].to_numpy(np.float64) for c in CELLS], 1)
    se = np.stack([t[f"{c}_lfcSE"].to_numpy(np.float64) for c in CELLS], 1)
    chrom = np.array([_norm_chr(v) for v in t["chr"].to_numpy()], dtype=object)
    klass = t["class"].astype(str).to_numpy(dtype=object)
    index: dict[str, int] = {}
    for i, s in enumerate(seq.to_numpy()):
        index.setdefault(s, i)
    for j, c in enumerate(CELLS):
        print(
            f"  {c}: finite log2FC {np.isfinite(y[:, j]).mean():.4%}, finite lfcSE {np.isfinite(se[:, j]).mean():.4%}"
        )
    return index, y, se, chrom, klass, seq.to_numpy()


def join(name, seqs, index, y, se, chrom, klass) -> dict:
    """Exact-sequence join; returns the matched rows and a loud report of what did not match."""
    seqs = [str(s).upper() for s in seqs]
    hit = np.array([index.get(s, -1) for s in seqs])
    ok = hit >= 0
    n = len(seqs)
    print(
        f"\n[{name}] n={n:,}  joined={int(ok.sum()):,} ({ok.mean():.4%})  unmatched={int((~ok).sum()):,}",
        flush=True,
    )
    if ok.sum() == 0:
        raise SystemExit(f"{name}: zero rows joined -- the sequence strings are not comparable")
    idx = hit[ok]
    out = dict(
        name=name,
        sequences=np.array([s for s, k in zip(seqs, ok) if k], dtype=object),
        y=y[idx],
        se=se[idx],
        chrom=chrom[idx],
        klass=klass[idx],
        row_in_pool=np.where(ok)[0],
        join_rate=float(ok.mean()),
        n_in=n,
    )
    cc = {c: int((out["chrom"] == c).sum()) for c in sorted(set(out["chrom"].tolist()))}
    print(f"  chromosomes: {cc}")
    finite_all = np.isfinite(out["y"]).all(1)
    print(
        f"  rows with all three cells finite: {int(finite_all.sum()):,} ({finite_all.mean():.4%})"
    )
    for j, c in enumerate(CELLS):
        print(
            f"    {c}: finite {np.isfinite(out['y'][:, j]).mean():.4%}  mean {np.nanmean(out['y'][:, j]):+.4f}  sd {np.nanstd(out['y'][:, j]):.4f}"
        )
    keep = np.isfinite(out["se"]).all(1) & (out["se"] <= 1.0).all(1)
    out["se_ok"] = keep
    print(f"  Gosai lfcSE<=1 in every cell: {int(keep.sum()):,} ({keep.mean():.4%})")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="/grid/wsbs/home_norepl/christen/ALBench-S2F")
    ap.add_argument(
        "--table", default="/grid/koo/home/christen/gosai_raw/DATA-Table_S2__MPRA_dataset.txt"
    )
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    repo = Path(a.repo)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    index, y, se, chrom, klass, seq_all = load_table(Path(a.table))

    tr = np.load(repo / "outputs/chr_split_cache/chr_train_all_alleles.npz", allow_pickle=True)
    va = np.load(repo / "outputs/chr_split_cache/chr_val_ref_only.npz", allow_pickle=True)
    te = np.load(repo / "data/k562/test_sets_ag_s2_chrsplit/genomic_oracle.npz", allow_pickle=True)
    print(f"\ntrain keys {tr.files}\nval keys {va.files}\ntest keys {te.files}", flush=True)

    TR = join("train", tr["sequences"], index, y, se, chrom, klass)
    VA = join("val_chr19_21_X", va["sequences"], index, y, se, chrom, klass)
    TE = join("test_chr7_13", te["sequences"], index, y, se, chrom, klass)

    # Holdouts are real: a leak here invalidates every number downstream, so it is fatal.
    bad_tr = sorted(set(TR["chrom"].tolist()) & (TEST_CHR | VAL_CHR))
    if bad_tr:
        raise SystemExit(f"TRAIN LEAK: held-out chromosomes {bad_tr} appear in the training rows")
    bad_te = sorted(set(TE["chrom"].tolist()) - TEST_CHR)
    bad_va = sorted(set(VA["chrom"].tolist()) - VAL_CHR)
    print(
        f"\nholdout check: train leaks {bad_tr or 'none'} | test non-{sorted(TEST_CHR)} {bad_te or 'none'} | val non-{sorted(VAL_CHR)} {bad_va or 'none'}"
    )
    overlap_tv = len(set(TR["sequences"].tolist()) & set(VA["sequences"].tolist()))
    overlap_tt = len(set(TR["sequences"].tolist()) & set(TE["sequences"].tolist()))
    print(f"sequence overlap train/val {overlap_tv}  train/test {overlap_tt}")
    if overlap_tv or overlap_tt:
        raise SystemExit(
            "TRAIN LEAK: a training sequence also appears in the validation or test set"
        )

    # The canonical chr7+13 genomic test set turns out to lie ENTIRELY inside Gosai's lfcSE<=1
    # filter, so "with and without the filter" is not a mask on it -- it needs the rows the
    # test-set build dropped. This is every Table S2 row on a test chromosome, a strict
    # superset, and it is the only place the unfiltered reliability ceiling can be measured.
    sup = np.isin(chrom, sorted(TEST_CHR))
    SUP = dict(
        sequences=np.array([s for s, k in zip(seq_all, sup) if k], dtype=object),
        y=y[sup],
        se=se[sup],
        chrom=chrom[sup],
    )
    SUP["se_ok"] = np.isfinite(SUP["se"]).all(1) & (SUP["se"] <= 1.0).all(1)
    canon = set(TE["sequences"].tolist())
    SUP["in_canonical"] = np.array([s in canon for s in SUP["sequences"]])
    print(
        f"\n[test_chr7_13_all] every Table S2 row on chr{sorted(TEST_CHR)}: n={len(SUP['sequences']):,}  "
        f"lfcSE<=1 everywhere {SUP['se_ok'].mean():.4%}  overlaps the canonical set {SUP['in_canonical'].mean():.4%}"
    )
    missing = len(canon) - int(SUP["in_canonical"].sum())
    if missing:
        raise SystemExit(
            f"the canonical test set is not a subset of its chromosome superset ({missing} rows missing)"
        )
    if len(set(SUP["sequences"].tolist()) & set(TR["sequences"].tolist())):
        raise SystemExit("TRAIN LEAK: a training sequence appears in the chr7/13 superset")

    # Train on rows whose three labels are all finite: a masked loss would silently train the
    # HepG2 head on a different subset than the K562 head, and nothing downstream would say so.
    keep = np.isfinite(TR["y"]).all(1)
    print(f"\ntraining rows kept (all three cells finite): {int(keep.sum()):,} of {len(keep):,}")

    payload = {
        "train_seqs": TR["sequences"][keep],
        "train_y": TR["y"][keep].astype(np.float32),
        "train_se": TR["se"][keep].astype(np.float32),
        "train_chrom": TR["chrom"][keep],
        "val_seqs": VA["sequences"],
        "val_y": VA["y"].astype(np.float32),
        "val_se": VA["se"].astype(np.float32),
        "val_se_ok": VA["se_ok"],
        "test_seqs": TE["sequences"],
        "test_y": TE["y"].astype(np.float32),
        "test_se": TE["se"].astype(np.float32),
        "test_se_ok": TE["se_ok"],
        "test_oracle_k562": np.asarray(te["oracle_mean"], np.float32)[TE["row_in_pool"]],
        "testall_seqs": SUP["sequences"],
        "testall_y": SUP["y"].astype(np.float32),
        "testall_se": SUP["se"].astype(np.float32),
        "testall_se_ok": SUP["se_ok"],
        "testall_in_canonical": SUP["in_canonical"],
        "cells": np.array(CELLS, dtype=object),
    }
    for k in ("val_y", "test_y"):
        fin = np.isfinite(payload[k]).all(1)
        print(f"{k}: all-three-finite {fin.mean():.4%}")

    # The npz itself used to carry NO provenance at all: not which table, not which split
    # caches, not which oracle produced `test_oracle_k562`, not when. Every rx190 arm is
    # built on this file and the oracle->real calibration is fitted on that column, and
    # this project has already shipped a corpus whose stored oracle labels predated the
    # checkpoints by four months with nothing in the file to say so. The sidecar report is
    # not enough -- it travels separately and the consumer reads the npz.
    prov = {
        "script": "scripts/analysis/mc180_prep_gosai_multicell_dec21.py",
        "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "table": str(a.table),
        "sources": {
            "train": "outputs/chr_split_cache/chr_train_all_alleles.npz",
            "val": "outputs/chr_split_cache/chr_val_ref_only.npz",
            "test": "data/k562/test_sets_ag_s2_chrsplit/genomic_oracle.npz",
        },
        # The stamps the test-set file carries, copied so the oracle behind
        # `test_oracle_k562` is readable from this file instead of inferred from a path.
        "test_oracle_k562": {
            "column": "oracle_mean",
            "routing": "all-folds ensemble mean (IN SAMPLE for chr7/13: oracle_v3 folds "
            "are a random split of the Gosai library, so these rows were trained on)",
            **{
                k: str(te[k])
                for k in ("oracle_id", "test_set_version", "relabeled_utc")
                if k in te.files
            },
        },
        "cells": list(CELLS),
        "n_train": int(keep.sum()),
        "holdout": {"test_chr": sorted(TEST_CHR), "val_chr": sorted(VAL_CHR)},
    }
    payload["provenance"] = np.array(json.dumps(prov))
    np.savez(out, **payload)

    rep = {
        "table": a.table,
        "cells": list(CELLS),
        "join": {
            d["name"]: {
                "n_in": d["n_in"],
                "n_joined": int(len(d["sequences"])),
                "rate": d["join_rate"],
                "se_ok_frac": float(d["se_ok"].mean()),
                "chrom": {
                    c: int((d["chrom"] == c).sum()) for c in sorted(set(d["chrom"].tolist()))
                },
            }
            for d in (TR, VA, TE)
        },
        "n_train_used": int(keep.sum()),
        "test_chr7_13_all": {
            "n": int(len(SUP["sequences"])),
            "se_ok_frac": float(SUP["se_ok"].mean()),
            "in_canonical_frac": float(SUP["in_canonical"].mean()),
        },
        "holdout_leaks": {
            "train": bad_tr,
            "test_off_chr": bad_te,
            "val_off_chr": bad_va,
            "seq_overlap_train_val": overlap_tv,
            "seq_overlap_train_test": overlap_tt,
        },
    }
    Path(str(out) + ".report.json").write_text(json.dumps(rep, indent=2))
    print(f"\nwrote {out} and {out}.report.json\nDONE_MC180_PREP", flush=True)


if __name__ == "__main__":
    main()
