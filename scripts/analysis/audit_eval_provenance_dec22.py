#!/usr/bin/env python
"""Provenance audit of the headline evaluation battery and of every labelled pool (Dec 22).

WHY THIS EXISTS. Three separate incidents in this project were silent label-provenance
faults, not crashes: a pre-oracle_v3 copy of the test sets surviving under the same
filenames; ``chr_train_all_alleles.npz`` carrying a column four months older than the
oracle_v3 checkpoints with no ``oracle_id`` to say so; and an in-sample ensemble column
(``oracle_labels``/``k562_ens``) sitting next to an out-of-fold one (``k562_label``) so
that the whole routing offset lands in their difference. None of them changed whether a
run finished. All of them changed what the numbers meant.

So this script asserts nothing from the documentation. It MEASURES, for every set we
evaluate on and every pool we train from: how many sequences, what they look like
(length, GC, duplicates, where they sit in k-mer space relative to genomic and random),
which oracle produced the label, which routing that label came from (checked against the
out-of-fold columns rather than taken from the filename), and whether the file carries a
stamp at all. Anything unstamped is reported as unverified rather than assumed fine.

Everything here is CPU-only and read-only. It writes one JSON and one text report.

    python scripts/analysis/audit_eval_provenance_dec22.py --out-dir <dir>
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path("/grid/wsbs/home_norepl/christen/ALBench-S2F")
EVAL_DIR = REPO / "data" / "k562" / "test_sets_ag_s2_chrsplit"
MULTICELL_DIR = Path("/grid/koo/home/christen/nov25_extra/eval_multicell")
OOF_DIR = REPO / "outputs" / "oracle_v3_sknsh" / "oof"
GOSAI = REPO / "data" / "k562" / "DATA-Table_S2__MPRA_dataset.txt"
POOL_ROOT = REPO / "outputs" / "grid_pools"
VAL_V0C = REPO / "outputs" / "val_variants" / "val_V0.npz"

TEST_CHROMS = ("chr7", "chr13")
VAL_CHROMS = ("chr19", "chr21", "chrX")


def norm_chrom(c) -> str:
    """Gosai's ``chr`` column holds bare ``7``/``13``/``X``; the holdout is named ``chr7``.

    The first pass of this audit compared the two directly and reported zero chr7 rows in a
    set that is nothing but chr7 and chr13 -- a holdout check that cannot fail is worse than
    none, so the normalisation lives in one function.
    """
    s = str(c).strip()
    return s if s.startswith("chr") else "chr" + s


OUT: dict = {}


def say(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------- primitives


def pearson(a, b):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3:
        return float("nan")
    a, b = a[m], b[m]
    a = a - a.mean()
    b = b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else float("nan")


def gc_frac(seqs):
    """GC fraction per sequence, vectorised over the byte view (a per-sequence loop does
    not finish at pool scale)."""
    b = np.frombuffer("".join(seqs).upper().encode(), dtype=np.uint8)
    lens = np.fromiter((len(s) for s in seqs), np.int64, len(seqs))
    ends = np.cumsum(lens)
    gc = ((b == ord("G")) | (b == ord("C"))).astype(np.int32)
    acgt = gc | ((b == ord("A")) | (b == ord("T"))).astype(np.int32)
    cgc = np.concatenate([[0], np.cumsum(gc)])
    cac = np.concatenate([[0], np.cumsum(acgt)])
    starts = ends - lens
    num = cgc[ends] - cgc[starts]
    den = np.maximum(cac[ends] - cac[starts], 1)
    return num / den, lens, int(len(b) - acgt.sum())


def kmer_matrix(seqs, k=5):
    """(N, 4**k) L1-normalised k-mer count matrix; non-ACGT k-mers dropped."""
    lut = np.full(256, -1, np.int64)
    for i, c in enumerate(b"ACGT"):
        lut[c] = i
    n = len(seqs)
    M = np.zeros((n, 4**k), np.float32)
    for i, s in enumerate(seqs):
        v = lut[np.frombuffer(s.upper().encode(), np.uint8)]
        if len(v) < k:
            continue
        w = np.lib.stride_tricks.sliding_window_view(v, k)
        ok = (w >= 0).all(1)
        if not ok.any():
            continue
        idx = (w[ok] * (4 ** np.arange(k - 1, -1, -1))).sum(1)
        np.add.at(M[i], idx, 1.0)
    s = M.sum(1, keepdims=True)
    np.divide(M, np.maximum(s, 1), out=M)
    return M


def js_div(p, q):
    p = np.asarray(p, np.float64) + 1e-12
    q = np.asarray(q, np.float64) + 1e-12
    p /= p.sum()
    q /= q.sum()
    m = 0.5 * (p + q)
    kl = lambda a, b: float((a * np.log2(a / b)).sum())  # noqa: E731
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def nn_cos_dist(Q, R, block=512):
    """Mean cosine distance from each row of Q to its nearest row in R."""
    Qn = Q / np.maximum(np.linalg.norm(Q, axis=1, keepdims=True), 1e-12)
    Rn = R / np.maximum(np.linalg.norm(R, axis=1, keepdims=True), 1e-12)
    best = np.empty(len(Qn), np.float32)
    for i in range(0, len(Qn), block):
        best[i : i + block] = (Qn[i : i + block] @ Rn.T).max(1)
    return float(np.mean(1.0 - best)), float(np.median(1.0 - best))


def q(x, qs=(0, 5, 25, 50, 75, 95, 100)):
    x = np.asarray(x, np.float64)
    x = x[np.isfinite(x)]
    return {f"p{p}": round(float(np.percentile(x, p)), 4) for p in qs}


def dup_stats(seqs):
    c = Counter(seqs)
    n_uniq = len(c)
    return {
        "n": len(seqs),
        "n_unique": n_uniq,
        "dup_frac": round(1 - n_uniq / max(len(seqs), 1), 5),
        "max_copies": max(c.values()) if c else 0,
    }


def z_scalar(z, key):
    if key not in z.files:
        return None
    a = z[key]
    try:
        return a.item() if a.ndim == 0 else None
    except Exception:
        return None


# ---------------------------------------------------------------- part 1


def part1_eval_sets():
    say("\n" + "=" * 90)
    say("PART 1  EVAL SET INVENTORY  (sequence content + K562/HepG2 labels)")
    say("=" * 90)
    rows = {}
    seq_cache = {}
    lab_cache = {}
    for p in sorted(EVAL_DIR.glob("*_oracle.npz")):
        name = p.name.replace("_oracle.npz", "")
        z = np.load(p, allow_pickle=True)
        if name == "snv":
            seqs = [str(s) for s in z["ref_sequences"]]
            lab = np.asarray(z["ref_mean"], np.float32)
        else:
            seqs = [str(s) for s in z["sequences"]]
            key = "oracle_mean" if "oracle_mean" in z.files else "oracle_labels"
            lab = np.asarray(z[key], np.float32)
        seq_cache[name] = seqs
        lab_cache[name] = np.asarray(lab, np.float64)
        gc, lens, n_bad = gc_frac(seqs)
        r = {
            "file": str(p),
            "oracle_id": z_scalar(z, "oracle_id"),
            "test_set_version": z_scalar(z, "test_set_version"),
            "relabeled_utc": z_scalar(z, "relabeled_utc"),
            "has_true_label": bool("true_label" in z.files or "true_ref_label" in z.files),
            "keys": list(z.files),
            **dup_stats(seqs),
            "len_min": int(lens.min()),
            "len_max": int(lens.max()),
            "n_non_acgt_bases": n_bad,
            "gc_mean": round(float(gc.mean()), 4),
            "gc_sd": round(float(gc.std()), 4),
            "gc_q": q(gc),
            "k562_mean": round(float(np.nanmean(lab)), 4),
            "k562_sd": round(float(np.nanstd(lab)), 4),
            "k562_q": q(lab),
        }
        if r["has_true_label"]:
            tl = np.asarray(
                z["true_label"] if "true_label" in z.files else z["true_ref_label"],
                np.float32,
            )
            r["true_label_mean"] = round(float(np.nanmean(tl)), 4)
            r["r_oracle_vs_true"] = round(pearson(lab, tl), 4)
        rows[name] = r
        say(
            f"{name:<16} n={r['n']:>6,}  dup={r['dup_frac']:.4f}  len={r['len_min']}-{r['len_max']}"
            f"  GC={r['gc_mean']:.3f}+-{r['gc_sd']:.3f}  K562 mean={r['k562_mean']:>7.3f} sd={r['k562_sd']:.3f}"
            f"  stamp={r['oracle_id']}  true_label={r['has_true_label']}"
        )

    # ---- multicell: HepG2, and the two routings side by side
    say("\n--- HepG2 + ROUTING (from eval_multicell) ---")
    say(
        f"{'set':<16}{'n':>7}{'order_ok':>9}{'HepG2 mean':>11}{'HepG2 sd':>9}"
        f"{'r(K,H) OOF':>11}{'r(K,H) ens':>11}{'r ens-vs-OOF':>13}{'mean|d|':>9}{'r store-OOF':>12}"
    )
    for name, r in rows.items():
        mp = MULTICELL_DIR / f"{name}_oracle.multicell.npz"
        if name == "snv":
            mp = MULTICELL_DIR / "snv_oracle.multicell.npz"
        if not mp.exists():
            r["multicell"] = None
            say(f"{name:<16}{'-- NO MULTICELL FILE: no HepG2 label exists for this set --':>95}")
            continue
        m = np.load(mp, allow_pickle=True)
        pre = "ref_" if name == "snv" else ""
        mseqs = [str(s) for s in m["ref_sequences" if name == "snv" else "sequences"]]
        order_ok = mseqs == seq_cache[name]
        k_ens = np.asarray(m[f"{pre}k562_ens"], np.float64)
        k_lab = np.asarray(m[f"{pre}k562_label"], np.float64)
        h_ens = np.asarray(m[f"{pre}hepg2_ens"], np.float64)
        h_lab = np.asarray(m[f"{pre}hepg2_label"], np.float64)
        stored = lab_cache[name]
        d = {
            "file": str(mp),
            "order_matches_eval_file": bool(order_ok),
            "hepg2_mean": round(float(np.nanmean(h_lab)), 4),
            "hepg2_sd": round(float(np.nanstd(h_lab)), 4),
            "hepg2_q": q(h_lab),
            "r_k562_hepg2_oof": round(pearson(k_lab, h_lab), 4),
            "r_k562_hepg2_ens": round(pearson(k_ens, h_ens), 4),
            "r_ens_vs_oof_k562": round(pearson(k_ens, k_lab), 4),
            "meanabsdiff_ens_vs_oof_k562": round(float(np.nanmean(np.abs(k_ens - k_lab))), 4),
            "r_stored_vs_oof_k562": round(pearson(stored, k_lab), 4),
            "meanabsdiff_stored_vs_oof": round(float(np.nanmean(np.abs(stored - k_lab))), 4),
            "r_stored_vs_ens_k562": round(pearson(stored, k_ens), 4),
            "meanabsdiff_stored_vs_ens": round(float(np.nanmean(np.abs(stored - k_ens))), 4),
            "k562_source_hist": dict(Counter(np.asarray(m[f"{pre}k562_source"]).tolist())),
            "hepg2_source_hist": dict(Counter(np.asarray(m[f"{pre}hepg2_source"]).tolist())),
            "pool_fold_mask_hist": dict(Counter(np.asarray(m[f"{pre}pool_fold_mask"]).tolist())),
            "n_hepg2_nonfinite": int((~np.isfinite(h_lab)).sum()),
            "n_k562_nonfinite": int((~np.isfinite(k_lab)).sum()),
        }
        r["multicell"] = d
        say(
            f"{name:<16}{len(mseqs):>7,}{str(order_ok):>9}{d['hepg2_mean']:>11.3f}{d['hepg2_sd']:>9.3f}"
            f"{d['r_k562_hepg2_oof']:>11.4f}{d['r_k562_hepg2_ens']:>11.4f}"
            f"{d['r_ens_vs_oof_k562']:>13.4f}{d['meanabsdiff_ens_vs_oof_k562']:>9.4f}"
            f"{d['r_stored_vs_oof_k562']:>12.4f}"
        )
    # one provenance blob, in full -- it is the only written record of the routing
    for cand in ("genomic", "ood"):
        mp = MULTICELL_DIR / f"{cand}_oracle.multicell.npz"
        if mp.exists():
            say(f"\n--- provenance string from {mp.name} ---")
            say(str(np.load(mp, allow_pickle=True)["provenance"]))
            break
    OUT["eval_sets"] = rows
    return seq_cache, lab_cache


# ---------------------------------------------------------------- part 2


def part2_oof_crosscheck(seq_cache, lab_cache):
    """Stored eval label vs the out-of-fold column computed over the 856k oracle pool."""
    say("\n" + "=" * 90)
    say("PART 2  LABEL ROUTING vs THE 856k OOF POOL")
    say("=" * 90)
    res = {}
    try:
        sys.path.insert(0, str(REPO))
        from scripts.build_full_oracle_cache import load_all_sequences

        pool_seqs, pool_true = load_all_sequences()
    except Exception as e:  # pragma: no cover
        say(f"[skip] cannot load oracle pool: {e}")
        OUT["oof_crosscheck"] = {"error": str(e)}
        return
    route = np.load(REPO / "data" / "k562" / "oracle_poolmap_v2.npy")
    say(f"pool rows={len(pool_seqs):,}  route hist={dict(Counter(route.tolist()))}")
    # the designed block sits at the tail of the pool: show its routing explicitly
    say(
        f"route over the last 22,962 rows (the designed block): {dict(Counter(route[-22962:].tolist()))}"
    )
    res["pool_n"] = len(pool_seqs)
    res["route_hist"] = {str(k): int(v) for k, v in Counter(route.tolist()).items()}
    res["designed_block_route_hist"] = {
        str(k): int(v) for k, v in Counter(route[-22962:].tolist()).items()
    }

    oof = {}
    for cell in ("k562", "hepg2", "sknsh"):
        p = OOF_DIR / f"oof_{cell}_pool.npz"
        if p.exists():
            z = np.load(p)
            oof[cell] = np.asarray(z["pred"], np.float64)
            say(
                f"OOF {cell}: present, n={len(oof[cell]):,}, nonfinite={int((~np.isfinite(oof[cell])).sum()):,}"
            )
        else:
            say(f"OOF {cell}: MISSING ({p})")
    res["oof_present"] = sorted(oof)

    index = {}
    for i, s in enumerate(pool_seqs):
        index.setdefault(str(s), i)
    say(f"pool unique sequences: {len(index):,} of {len(pool_seqs):,}")
    res["pool_unique"] = len(index)

    say(
        f"\n{'set':<16}{'in pool %':>11}{'r stored-OOF':>14}{'mean|d|':>9}"
        f"{'r stored-true':>14}{'r OOF-true':>12}"
    )
    for name, seqs in seq_cache.items():
        idx = np.array([index.get(s, -1) for s in seqs])
        hit = idx >= 0
        stored = lab_cache[name]
        d = {"frac_in_oracle_pool": round(float(hit.mean()), 4), "n_in_pool": int(hit.sum())}
        if hit.sum() > 10 and "k562" in oof:
            o = oof["k562"][idx[hit]]
            d["r_stored_vs_oof_k562"] = round(pearson(stored[hit], o), 4)
            d["meanabsdiff_stored_vs_oof_k562"] = round(
                float(np.nanmean(np.abs(stored[hit] - o))), 4
            )
            t = pool_true[idx[hit]]
            d["r_stored_vs_measured"] = round(pearson(stored[hit], t), 4)
            d["r_oof_vs_measured"] = round(pearson(o, t), 4)
            d["route_hist"] = {str(k): int(v) for k, v in Counter(route[idx[hit]].tolist()).items()}
        res[name] = d
        say(
            f"{name:<16}{100 * d['frac_in_oracle_pool']:>10.2f}%"
            f"{d.get('r_stored_vs_oof_k562', float('nan')):>14.4f}"
            f"{d.get('meanabsdiff_stored_vs_oof_k562', float('nan')):>9.4f}"
            f"{d.get('r_stored_vs_measured', float('nan')):>14.4f}"
            f"{d.get('r_oof_vs_measured', float('nan')):>12.4f}"
        )
    OUT["oof_crosscheck"] = res
    return index, pool_seqs


# ---------------------------------------------------------------- part 3


def part3_genomic_and_holdouts(seq_cache):
    say("\n" + "=" * 90)
    say("PART 3  GENOMIC PURITY AND CHROMOSOME HOLDOUTS")
    say("=" * 90)
    import pandas as pd

    df = pd.read_csv(GOSAI, sep="\t", low_memory=False)
    say(f"Gosai table: {len(df):,} rows, columns={list(df.columns)}")
    say(f"  class hist: {dict(df['class'].value_counts())}")
    say(f"  data_project hist: {dict(df['data_project'].value_counts().head(20))}")
    df["chrom"] = [norm_chrom(c) for c in df["chr"]]
    say(f"  chrom hist (normalised): {dict(df['chrom'].value_counts())}")
    seq2chr = dict(zip(df["sequence"].astype(str), df["chrom"].astype(str)))
    seq2cls = dict(zip(df["sequence"].astype(str), df["class"].astype(str)))
    seq2proj = dict(zip(df["sequence"].astype(str), df["data_project"].astype(str)))
    res = {
        "gosai_n": int(len(df)),
        "gosai_class_hist": {str(k): int(v) for k, v in df["class"].value_counts().items()},
        "gosai_project_hist": {
            str(k): int(v) for k, v in df["data_project"].value_counts().items()
        },
        "measured_cells": {
            c: int(df[c].notna().sum())
            for c in ("K562_log2FC", "HepG2_log2FC", "SKNSH_log2FC")
            if c in df.columns
        },
    }
    say(f"  measured per cell: {res['measured_cells']}")
    # The REAL measured cross-cell correlation, which is what the oracle labels are
    # supposed to reproduce; the designed set's own file is checked separately because it
    # is not in this table.
    res["measured_cross_cell_r"] = {
        "K562_vs_HepG2": round(pearson(df["K562_log2FC"], df["HepG2_log2FC"]), 4),
        "K562_vs_SKNSH": round(pearson(df["K562_log2FC"], df["SKNSH_log2FC"]), 4),
        "HepG2_vs_SKNSH": round(pearson(df["HepG2_log2FC"], df["SKNSH_log2FC"]), 4),
    }
    say(f"  measured cross-cell r (all 798,064 Gosai rows): {res['measured_cross_cell_r']}")
    dpath = REPO / "data" / "k562" / "test_sets" / "test_ood_designed_k562.tsv"
    if dpath.exists():
        dd = pd.read_csv(dpath, sep="\t", nrows=200000)
        res["designed_tsv_columns"] = list(dd.columns)
        res["designed_tsv_n"] = int(len(dd))
        res["designed_tsv_nonnull"] = {c: int(dd[c].notna().sum()) for c in dd.columns}
        say(f"  designed source tsv: n={len(dd):,} columns={list(dd.columns)}")
        say(f"    non-null per column: {res['designed_tsv_nonnull']}")
        for c in ("class", "data_project", "design_method", "method", "source"):
            if c in dd.columns:
                say(f"    {c} hist: {dict(dd[c].value_counts().head(20))}")
                res[f"designed_tsv_{c}_hist"] = {
                    str(k): int(v) for k, v in dd[c].value_counts().items()
                }

    val_seqs = set()
    if VAL_V0C.exists():
        zz = np.load(VAL_V0C, allow_pickle=True)
        val_seqs = {str(s) for s in zz["sequences"]}
        say(f"val_V0c: {len(val_seqs):,} unique sequences, stamp={z_scalar(zz, 'oracle_id')}")
        res["val_v0c_n"] = len(val_seqs)
        res["val_v0c_stamp"] = z_scalar(zz, "oracle_id")
        vch = Counter(seq2chr.get(s, "NOT_IN_GOSAI") for s in val_seqs)
        say(f"val_V0c chrom hist: {dict(vch)}")
        res["val_v0c_chrom_hist"] = {str(k): int(v) for k, v in vch.items()}

    say(
        f"\n{'set':<16}{'%mapped':>9}{'chr7':>8}{'chr13':>8}{'chr19':>8}{'chr21':>8}{'chrX':>8}"
        f"{'other':>8}{'unmapped':>10}{'val_overlap':>12}"
    )
    per = {}
    for name, seqs in seq_cache.items():
        ch = [seq2chr.get(s, "UNMAPPED") for s in seqs]
        c = Counter(ch)
        other = sum(v for k, v in c.items() if k not in TEST_CHROMS + VAL_CHROMS + ("UNMAPPED",))
        ov = len(set(seqs) & val_seqs) if val_seqs else -1
        per[name] = {
            "chrom_hist": {str(k): int(v) for k, v in c.most_common()},
            "n_unmapped": int(c.get("UNMAPPED", 0)),
            "n_test_chroms": int(c.get("chr7", 0) + c.get("chr13", 0)),
            "n_val_chroms": int(sum(c.get(x, 0) for x in VAL_CHROMS)),
            "n_other_chroms": int(other),
            "val_v0c_seq_overlap": ov,
            "class_hist": {
                str(k): int(v)
                for k, v in Counter(seq2cls.get(s, "UNMAPPED") for s in seqs).most_common(8)
            },
            "project_hist": {
                str(k): int(v)
                for k, v in Counter(seq2proj.get(s, "UNMAPPED") for s in seqs).most_common(8)
            },
        }
        mapped = 100 * (1 - c.get("UNMAPPED", 0) / max(len(seqs), 1))
        say(
            f"{name:<16}{mapped:>8.1f}%{c.get('chr7', 0):>8,}{c.get('chr13', 0):>8,}"
            f"{c.get('chr19', 0):>8,}{c.get('chr21', 0):>8,}{c.get('chrX', 0):>8,}"
            f"{other:>8,}{c.get('UNMAPPED', 0):>10,}{ov:>12,}"
        )
    say("\nclass / project composition of the sets that map into Gosai:")
    for name, d in per.items():
        if d["n_unmapped"] < len(seq_cache[name]):
            say(f"  {name:<16} class={d['class_hist']}  project={d['project_hist']}")
    res["per_set"] = per
    OUT["genomic_holdouts"] = res
    return seq2chr


# ---------------------------------------------------------------- part 4


def part4_perturbation_position(seq_cache, rng_seed=0):
    say("\n" + "=" * 90)
    say("PART 4  WHERE EACH SET SITS IN SEQUENCE SPACE (5-mer)")
    say("=" * 90)
    rng = np.random.default_rng(rng_seed)
    K = 5
    sub = {}
    for name, seqs in seq_cache.items():
        n = min(4000, len(seqs))
        sel = rng.choice(len(seqs), n, replace=False)
        sub[name] = kmer_matrix([seqs[i] for i in sel], K)
    cent = {n: M.mean(0) for n, M in sub.items()}
    # The two reference sets are compared against a DISJOINT half of themselves. Scoring
    # genomic against the same genomic rows returns a nearest-neighbour distance of exactly
    # zero, which is not a baseline -- it is the query finding itself, and it makes every
    # other set look far from genomic by comparison. The split gives genomic and random an
    # honest within-set baseline on the same scale as everything else.
    gref = sub.get("genomic")
    rref = sub.get("random_32k")
    gref_a = gref[::2] if gref is not None else None
    rref_a = rref[::2] if rref is not None else None
    res = {}
    say(
        f"\n{'set':<16}{'JS->genomic':>13}{'JS->random':>12}{'position':>10}"
        f"{'NNdist->gen':>13}{'NNdist->rand':>14}{'frac edited':>13}{'mean|edits|':>12}"
    )
    gen_seqs = seq_cache.get("genomic", [])
    for name, M in sub.items():
        jg = js_div(cent[name], cent["genomic"]) if "genomic" in cent else float("nan")
        jr = js_div(cent[name], cent["random_32k"]) if "random_32k" in cent else float("nan")
        pos = jg / (jg + jr) if (jg + jr) > 0 else float("nan")
        # a query set is scored against the full reference, except the reference itself,
        # which is scored against its own disjoint half
        gq = M[1::2][:1500] if name == "genomic" else M[:1500]
        rq = M[1::2][:1500] if name == "random_32k" else M[:1500]
        gr = gref_a if name == "genomic" else gref
        rr = rref_a if name == "random_32k" else rref
        nng = nn_cos_dist(gq, gr[:8000])[0] if gr is not None else float("nan")
        nnr = nn_cos_dist(rq, rr[:8000])[0] if rr is not None else float("nan")
        d = {
            "js_to_genomic": round(jg, 5),
            "js_to_random": round(jr, 5),
            "position_0gen_1rand": round(pos, 4),
            "nn_cos_dist_to_genomic": round(nng, 5),
            "nn_cos_dist_to_random": round(nnr, 5),
        }
        # row-aligned edit distance to the genomic parent, when the set is the same size
        if gen_seqs and len(seq_cache[name]) == len(gen_seqs) and name != "genomic":
            a, b = seq_cache[name], gen_seqs
            idx = rng.choice(len(a), min(3000, len(a)), replace=False)
            same_len = [i for i in idx if len(a[i]) == len(b[i])]
            if len(same_len) > 50:
                frac = np.array(
                    [sum(x != y for x, y in zip(a[i], b[i])) / max(len(b[i]), 1) for i in same_len]
                )
                d["aligned_to_genomic_rowwise"] = True
                d["frac_rows_same_length"] = round(len(same_len) / len(idx), 4)
                d["mean_frac_bases_changed"] = round(float(frac.mean()), 5)
                d["frac_rows_identical_to_parent"] = round(float((frac == 0).mean()), 5)
            lendiff = np.array([len(a[i]) - len(b[i]) for i in idx])
            d["mean_len_delta_vs_genomic"] = round(float(lendiff.mean()), 3)
            d["frac_len_changed"] = round(float((lendiff != 0).mean()), 4)
        res[name] = d
        say(
            f"{name:<16}{d['js_to_genomic']:>13.5f}{d['js_to_random']:>12.5f}"
            f"{d['position_0gen_1rand']:>10.4f}{d['nn_cos_dist_to_genomic']:>13.5f}"
            f"{d['nn_cos_dist_to_random']:>14.5f}"
            f"{d.get('mean_frac_bases_changed', float('nan')):>13.5f}"
            f"{d.get('frac_len_changed', float('nan')):>12.4f}"
        )
    OUT["sequence_space"] = res


# ---------------------------------------------------------------- part 5


def part5_random_family(seq_cache):
    say("\n" + "=" * 90)
    say("PART 5  THE RANDOM FAMILY: DOES THE GC SWEEP SWEEP?")
    say("=" * 90)
    res = {}
    for name in ("random_32k", "random_10k", "gc_sweep", "gc_matched", "dinuc_shuffle", "genomic"):
        if name not in seq_cache:
            continue
        gc, _, _ = gc_frac(seq_cache[name])
        h, edges = np.histogram(gc, bins=np.arange(0.0, 1.01, 0.05))
        res[name] = {
            "gc_mean": round(float(gc.mean()), 4),
            "gc_sd": round(float(gc.std()), 4),
            "gc_min": round(float(gc.min()), 4),
            "gc_max": round(float(gc.max()), 4),
            "hist_0.05_bins": h.tolist(),
        }
        say(f"{name:<14} GC {gc.mean():.3f}+-{gc.std():.3f} range [{gc.min():.3f},{gc.max():.3f}]")
        say(f"               hist(0.05 bins): {h.tolist()}")
    p = EVAL_DIR / "gc_sweep_oracle.npz"
    if p.exists():
        z = np.load(p, allow_pickle=True)
        if "gc_bin" in z.files:
            gb = np.asarray(z["gc_bin"], np.float64)
            gc, _, _ = gc_frac([str(s) for s in z["sequences"]])
            say("\ngc_sweep: declared gc_bin vs MEASURED GC")
            say(f"{'gc_bin':>8}{'n':>8}{'measured mean':>16}{'sd':>9}{'bias':>9}")
            tab = []
            for b in np.unique(gb):
                m = gb == b
                tab.append(
                    {
                        "gc_bin": round(float(b), 4),
                        "n": int(m.sum()),
                        "measured_mean": round(float(gc[m].mean()), 4),
                        "measured_sd": round(float(gc[m].std()), 4),
                        "bias": round(float(gc[m].mean() - b), 4),
                    }
                )
                say(
                    f"{b:>8.3f}{int(m.sum()):>8,}{gc[m].mean():>16.4f}"
                    f"{gc[m].std():>9.4f}{gc[m].mean() - b:>9.4f}"
                )
            res["gc_sweep_bins"] = tab
            res["gc_sweep_r_bin_vs_measured"] = round(pearson(gb, gc), 4)
            say(f"r(declared bin, measured GC) = {res['gc_sweep_r_bin_vs_measured']:.4f}")
            # does activity actually move with GC?
            lab = np.asarray(z["oracle_mean"], np.float64)
            res["gc_sweep_r_gc_vs_activity"] = round(pearson(gc, lab), 4)
            say(f"r(measured GC, oracle activity) = {res['gc_sweep_r_gc_vs_activity']:.4f}")
    OUT["random_family"] = res


# ---------------------------------------------------------------- part 6


def part6_pools(seq2chr):
    say("\n" + "=" * 90)
    say("PART 6  POOL LABEL PROVENANCE  (every labelled .npz we train from)")
    say("=" * 90)
    files = sorted(glob.glob(str(POOL_ROOT / "**" / "*.npz"), recursive=True))
    extra = [str(p) for p in REPO.rglob("chr_train_all_alleles.npz")]
    files += extra
    say(f"{len(files):,} pool files found (plus {len(extra)} chr_train_all_alleles copies)")
    rows = []
    unstamped, wrongstamp, nolabel, hashepg2 = [], [], [], []
    for f in files:
        try:
            z = np.load(f, allow_pickle=True)
        except Exception as e:
            rows.append({"file": f, "error": str(e)})
            continue
        ks = set(z.files)
        oid = z_scalar(z, "oracle_id")
        lab_key = next(
            (k for k in ("oracle_labels", "oracle_mean", "labels", "y") if k in ks), None
        )
        n = (
            int(z[lab_key].shape[0])
            if lab_key
            else (int(z["sequences"].shape[0]) if "sequences" in ks else -1)
        )
        r = {
            "file": f,
            "n": n,
            "oracle_id": oid,
            "strategy": z_scalar(z, "strategy"),
            "seed": z_scalar(z, "seed"),
            "label_key": lab_key,
            "has_hepg2": any("hepg2" in k.lower() for k in ks),
            "has_sknsh": any("sknsh" in k.lower() for k in ks),
            "keys": sorted(ks),
        }
        rows.append(r)
        if oid is None:
            unstamped.append(f)
        elif str(oid) != "oracle_v3":
            wrongstamp.append((f, oid))
        if lab_key is None:
            nolabel.append(f)
        if r["has_hepg2"]:
            hashepg2.append(f)
    say(f"  stamped oracle_v3 : {sum(1 for r in rows if r.get('oracle_id') == 'oracle_v3'):,}")
    say(f"  UNSTAMPED         : {len(unstamped):,}")
    for f in unstamped[:40]:
        say(f"      {f}")
    if len(unstamped) > 40:
        say(f"      ... and {len(unstamped) - 40} more")
    say(f"  WRONG STAMP       : {len(wrongstamp):,}  {wrongstamp[:10]}")
    say(f"  NO LABEL COLUMN   : {len(nolabel):,}  {nolabel[:10]}")
    say(f"  carries a HepG2 column : {len(hashepg2):,}")
    for f in hashepg2[:20]:
        say(f"      {f}")
    say(f"  carries a SK-N-SH column: {sum(1 for r in rows if r.get('has_sknsh')):,}")
    OUT["pools"] = {
        "n_files": len(files),
        "n_stamped_v3": sum(1 for r in rows if r.get("oracle_id") == "oracle_v3"),
        "unstamped": unstamped,
        "wrong_stamp": [[a, str(b)] for a, b in wrongstamp],
        "no_label_column": nolabel,
        "with_hepg2": hashepg2,
        "rows": rows,
    }

    # holdout breach: map every nested/reps pool back to a Gosai chromosome
    say("\n--- chromosome holdout check on the canonical nested pools ---")
    say(
        f"{'pool':<44}{'%mapped':>9}{'chr7':>7}{'chr13':>7}{'chr19':>7}{'chr21':>7}{'chrX':>7}{'BREACH':>8}"
    )
    breach = {}
    for f in sorted(glob.glob(str(POOL_ROOT / "k562_nested" / "*_d10000.npz"))) + sorted(
        glob.glob(str(POOL_ROOT / "k562_nested" / "*_d100000.npz"))
    ):
        z = np.load(f, allow_pickle=True)
        if "sequences" not in z.files:
            continue
        seqs = [str(s) for s in z["sequences"]]
        c = Counter(seq2chr.get(s, "UNMAPPED") for s in seqs)
        held = sum(c.get(x, 0) for x in TEST_CHROMS + VAL_CHROMS)
        mapped = 100 * (1 - c.get("UNMAPPED", 0) / max(len(seqs), 1))
        breach[os.path.basename(f)] = {
            "n": len(seqs),
            "pct_mapped": round(mapped, 2),
            "chrom_hist": {str(k): int(v) for k, v in c.most_common(10)},
            "n_heldout": int(held),
            "frac_heldout_of_mapped": round(held / max(len(seqs) - c.get("UNMAPPED", 0), 1), 5),
            "dup_frac": dup_stats(seqs)["dup_frac"],
        }
        say(
            f"{os.path.basename(f):<44}{mapped:>8.1f}%{c.get('chr7', 0):>7,}{c.get('chr13', 0):>7,}"
            f"{c.get('chr19', 0):>7,}{c.get('chr21', 0):>7,}{c.get('chrX', 0):>7,}{held:>8,}"
        )
    OUT["pool_holdouts"] = breach


# ---------------------------------------------------------------- part 7


def part7_contamination(seq_cache):
    """Does any training pool contain a sequence we later score on?

    AUDIT_NOV2 records 285-303 sequences shared between the ``gc_matched`` training pool
    and the ``gc_sweep`` test set, with identical labels and a fixed index offset -- a
    student trained on that pool is flattered on that test set and nothing says so. One
    shared index is the cheapest check there is, so it is run over every pool rather than
    over the one pair the incident happened to be about.
    """
    say("\n" + "=" * 90)
    say("PART 7  TRAIN/TEST CONTAMINATION: EVAL SEQUENCES INSIDE TRAINING POOLS")
    say("=" * 90)
    # one sequence -> every eval set it belongs to
    where: dict[str, list[str]] = {}
    for name, seqs in seq_cache.items():
        for s in seqs:
            where.setdefault(s, []).append(name)
    say(f"{len(where):,} distinct eval sequences over {len(seq_cache)} sets")

    say("\n--- overlap BETWEEN eval sets (shared sequences) ---")
    names = sorted(seq_cache)
    sets = {n: set(seq_cache[n]) for n in names}
    pairs = {}
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            k = len(sets[a] & sets[b])
            if k:
                pairs[f"{a}|{b}"] = k
                say(f"  {a} & {b}: {k:,}")
    if not pairs:
        say("  (none)")

    say("\n--- eval sequences found inside each training pool ---")
    files = sorted(glob.glob(str(POOL_ROOT / "**" / "*.npz"), recursive=True))
    hits = {}
    for f in files:
        try:
            z = np.load(f, allow_pickle=True)
            if "sequences" not in z.files:
                continue
            seqs = [str(s) for s in z["sequences"]]
        except Exception:
            continue
        c: Counter = Counter()
        for s in seqs:
            for nm in where.get(s, ()):
                c[nm] += 1
        if c:
            hits[f] = {"n_pool": len(seqs), "per_eval_set": dict(c)}
            say(f"  {f.replace(str(POOL_ROOT) + '/', ''):<52} n={len(seqs):>7,}  {dict(c)}")
    if not hits:
        say("  (no training pool contains any eval sequence)")
    OUT["contamination"] = {
        "eval_pair_overlap": pairs,
        "pools_with_eval_sequences": hits,
        "n_pools_scanned": len(files),
    }


# ---------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--skip", default="", help="comma list of parts to skip, e.g. 2,6")
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    skip = {s.strip() for s in a.skip.split(",") if s.strip()}

    seq_cache, lab_cache = part1_eval_sets()
    if "2" not in skip:
        part2_oof_crosscheck(seq_cache, lab_cache)
    seq2chr = part3_genomic_and_holdouts(seq_cache) if "3" not in skip else {}
    if "4" not in skip:
        part4_perturbation_position(seq_cache)
    if "5" not in skip:
        part5_random_family(seq_cache)
    if "6" not in skip:
        part6_pools(seq2chr)
    if "7" not in skip:
        part7_contamination(seq_cache)

    out = a.out_dir / "audit_eval_provenance_dec22.json"
    out.write_text(json.dumps(OUT, indent=1, default=str))
    say(f"\nwrote {out}")
    say("sha256 of this script: " + hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16])


if __name__ == "__main__":
    main()
