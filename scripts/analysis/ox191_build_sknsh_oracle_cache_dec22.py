#!/usr/bin/env python
"""Build the SK-N-SH label cache and fold map for a third oracle_v3 ensemble (arm ox191).

WHY: K562 (`oracle_v3`) and HepG2 (`oracle_v3_hepg2`) are both AlphaGenome fine-tunes over
the SAME 856,252-row pool under the SAME chromosome fold map, so a number from one is
comparable with a number from the other. SK-N-SH is the gap, and its absence is what forces
the current pilot to mask 9% of the label cells. This produces the two artefacts the
existing training script needs for a third ensemble -- `cache/all_labels.npy` (pool-aligned
SK-N-SH log2FC) and a pool-aligned fold map -- so that nothing about the recipe has to
change.

Two things are deliberately NOT inherited from the K562/HepG2 builds:

* **Gosai's reliability filter is applied.** SK-N-SH is the noisiest of the three cells, so
  a row whose replicate lfcSE exceeds 1 in any cell is dropped from train/val/test by
  setting its fold id to -1 (the training script already treats -1 as "not in any split").
  It is a mask, not a deletion: the row keeps its natural fold in the ROUTING map, so a
  later out-of-fold pass can still score it with a model that never saw it.
* **Two maps, not one.** `poolmap_sknsh_train.npy` says who may TRAIN on a row;
  `poolmap_sknsh_route.npy` (a copy of the shared map) says which single fold model SCORES
  it out of fold. Keeping them separate is what stops the OOF column mixing a one-model
  routing for kept rows with a ten-model mean for dropped ones -- the exact failure that
  put a 0.18 mean offset between `oracle_labels` and `k562_label`.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

CELLS = ("K562", "HepG2", "SKNSH")
N_FOLDS = 10
N_REF = 798_064
N_ALT = 35_226
N_OOD = 22_962
POOL = N_REF + N_ALT + N_OOD  # 856,252


def _finite(a: np.ndarray) -> np.ndarray:
    return np.isfinite(a)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument(
        "--table",
        type=Path,
        required=True,
        help="Gosai Table S2. Asserted identical to the copy the pool order comes from.",
    )
    ap.add_argument("--ol46-sknsh", type=Path, required=True)
    ap.add_argument("--poolmap", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--se-max", type=float, default=1.0)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {"se_max": args.se_max}

    # ── pool order ────────────────────────────────────────────────────────────
    import sys

    sys.path.insert(0, str(args.repo))
    from scripts.build_full_oracle_cache import load_all_sequences

    all_seqs, k562_labels = load_all_sequences()
    assert len(all_seqs) == POOL, f"pool is {len(all_seqs):,}, expected {POOL:,}"
    print(f"[pool] {len(all_seqs):,} sequences", flush=True)

    # ── Table S2 ──────────────────────────────────────────────────────────────
    cols = ["IDs", "chr", "class", "sequence", *[f"{c}_log2FC" for c in CELLS]]
    cols += [f"{c}_lfcSE" for c in CELLS]
    t = pd.read_csv(args.table, sep="\t", low_memory=False, usecols=cols)
    assert len(t) == N_REF, f"Table S2 has {len(t):,} rows, expected {N_REF:,}"
    tseq = t["sequence"].astype(str).str.upper().to_numpy()

    # The pool's first N_REF rows ARE this table, in table order. Assert it rather than
    # trust it: a silently reordered or re-released table would put every label on the
    # wrong sequence and still train to a plausible number.
    mism = sum(1 for i in range(N_REF) if str(all_seqs[i]).upper() != tseq[i])
    assert mism == 0, f"{mism:,} of the first {N_REF:,} pool rows disagree with the table"
    print(f"[ref] {N_REF:,} rows align with the table exactly", flush=True)

    y = np.stack([t[f"{c}_log2FC"].to_numpy(np.float64) for c in CELLS], 1)
    se = np.stack([t[f"{c}_lfcSE"].to_numpy(np.float64) for c in CELLS], 1)
    ids = t["IDs"].astype(str).to_numpy()
    chrom = t["chr"].astype(str).to_numpy()

    # ── labels, pool-aligned ──────────────────────────────────────────────────
    lab = np.full(POOL, np.nan, dtype=np.float64)
    lse = np.full(POOL, np.nan, dtype=np.float64)
    src = np.zeros(POOL, dtype=np.int8)  # 0 ref, 1 alt, 2 ood designed

    s_idx = CELLS.index("SKNSH")
    lab[:N_REF] = y[:, s_idx]
    lse[:N_REF] = se[:, s_idx]

    # alt alleles: the SNV file carries K562 columns only, so SK-N-SH comes from the
    # alt oligo's own Table S2 row, joined on its ID. The sequence is re-checked after
    # the join, which is what makes a wrong join impossible to miss.
    snv_candidates = [
        args.repo / "data/k562/test_sets/test_snv_pairs_hashfrag.tsv",
        args.repo / "data/k562/test_sets/deprecated_hashfrag/test_snv_pairs_hashfrag.tsv",
    ]
    snv_path = next(p for p in snv_candidates if p.exists())
    snv = pd.read_csv(snv_path, sep="\t")
    assert len(snv) == N_ALT, f"SNV file has {len(snv):,} rows, expected {N_ALT:,}"
    row_of_id = {v: i for i, v in enumerate(ids)}
    alt_ids = snv["IDs_alt"].astype(str).to_numpy()
    alt_seq = snv["sequence_alt"].astype(str).str.upper().to_numpy()
    hit = np.array([row_of_id.get(v, -1) for v in alt_ids])
    ok = hit >= 0
    seq_ok = ok & np.array(
        [bool(h >= 0 and tseq[h] == s) for h, s in zip(hit, alt_seq)], dtype=bool
    )
    print(
        f"[alt] id-joined {ok.sum():,}/{N_ALT:,}; sequence re-checked {seq_ok.sum():,}",
        flush=True,
    )
    assert seq_ok.sum() > 0.95 * N_ALT, "alt join is too incomplete to trust"
    sl = slice(N_REF, N_REF + N_ALT)
    lab[sl] = np.where(seq_ok, y[np.clip(hit, 0, None), s_idx], np.nan)
    lse[sl] = np.where(seq_ok, se[np.clip(hit, 0, None), s_idx], np.nan)
    alt_se3 = np.where(
        seq_ok[:, None], se[np.clip(hit, 0, None)], np.nan
    )  # for the three-cell filter
    src[sl] = 1

    # OOD designed: not in Table S2 at all. Same source the HepG2 build used, the OL46
    # validation library, joined on ID.
    ood = pd.read_csv(args.repo / "data/k562/test_sets/test_ood_designed_k562.tsv", sep="\t")
    assert len(ood) == N_OOD, f"OOD file has {len(ood):,} rows, expected {N_OOD:,}"
    ol = pd.read_csv(args.ol46_sknsh, sep="\t", low_memory=False)
    ol_lfc = dict(zip(ol["ID"].astype(str), ol["log2FoldChange"].astype(float)))
    ol_se = dict(zip(ol["ID"].astype(str), ol["lfcSE"].astype(float)))
    ood_ids = ood["ID"].astype(str).to_numpy()
    od = slice(N_REF + N_ALT, POOL)
    lab[od] = np.array([ol_lfc.get(v, np.nan) for v in ood_ids])
    lse[od] = np.array([ol_se.get(v, np.nan) for v in ood_ids])
    src[od] = 2
    print(
        f"[ood] OL46 SK-N-SH joined {int(_finite(lab[od]).sum()):,}/{N_OOD:,}",
        flush=True,
    )

    # ── Gosai's filter ────────────────────────────────────────────────────────
    # "lfcSE <= 1 in all three cells", applied to the rows that HAVE three cells. A
    # designed OL46 row is not in Table S2, so it is held to its own lfcSE alone.
    se3 = np.full((POOL, 3), np.nan)
    se3[:N_REF] = se
    se3[sl] = alt_se3
    keep = np.zeros(POOL, dtype=bool)
    three = src < 2
    keep[three] = np.all(_finite(se3[three]) & (se3[three] <= args.se_max), axis=1)
    keep[~three] = _finite(lab[od]) & _finite(lse[od]) & (lse[od] <= args.se_max)
    keep &= _finite(lab)

    ref_keep = int(keep[:N_REF].sum())
    print(
        f"[filter] ref kept {ref_keep:,}/{N_REF:,} ({ref_keep / N_REF:.4%})  "
        f"alt kept {int(keep[sl].sum()):,}/{N_ALT:,}  ood kept {int(keep[od].sum()):,}/{N_OOD:,}",
        flush=True,
    )
    report["kept"] = {
        "ref": ref_keep,
        "alt": int(keep[sl].sum()),
        "ood": int(keep[od].sum()),
        "total": int(keep.sum()),
    }

    # ── reliability ceiling ───────────────────────────────────────────────────
    # r_max = sqrt(1 - E[se^2]/Var(y)): the correlation a perfect predictor of the TRUE
    # activity would reach against this noisy measurement. Reported for both the raw and
    # the filtered library, because the filter moves it a long way in this cell.
    def ceiling(yy, ss):
        m = _finite(yy) & _finite(ss)
        rel = 1.0 - float(np.mean(ss[m] ** 2)) / float(np.var(yy[m]))
        return {"n": int(m.sum()), "reliability": rel, "ceiling_r": float(np.sqrt(max(rel, 0.0)))}

    report["ceiling"] = {}
    for j, c in enumerate(CELLS):
        report["ceiling"][c] = {
            "all_ref": ceiling(y[:, j], se[:, j]),
            "filtered_ref": ceiling(
                np.where(keep[:N_REF], y[:, j], np.nan), np.where(keep[:N_REF], se[:, j], np.nan)
            ),
        }
        cc = report["ceiling"][c]
        print(
            f"[ceiling] {c:<6} all n={cc['all_ref']['n']:,} rel={cc['all_ref']['reliability']:.4f} "
            f"r_max={cc['all_ref']['ceiling_r']:.4f} | filtered "
            f"rel={cc['filtered_ref']['reliability']:.4f} r_max={cc['filtered_ref']['ceiling_r']:.4f}",
            flush=True,
        )

    # ── cross-cell correlation on REAL labels ─────────────────────────────────
    report["real_cross_cell"] = {}
    for a in range(3):
        for b in range(a + 1, 3):
            m = _finite(y[:, a]) & _finite(y[:, b])
            mk = m & keep[:N_REF]
            report["real_cross_cell"][f"{CELLS[a]}~{CELLS[b]}"] = {
                "all_ref": {"n": int(m.sum()), "r": float(np.corrcoef(y[m, a], y[m, b])[0, 1])},
                "filtered_ref": {
                    "n": int(mk.sum()),
                    "r": float(np.corrcoef(y[mk, a], y[mk, b])[0, 1]),
                },
            }
            e = report["real_cross_cell"][f"{CELLS[a]}~{CELLS[b]}"]
            print(
                f"[real r] {CELLS[a]}~{CELLS[b]}: all {e['all_ref']['r']:.4f} "
                f"(n={e['all_ref']['n']:,})  filtered {e['filtered_ref']['r']:.4f} "
                f"(n={e['filtered_ref']['n']:,})",
                flush=True,
            )

    # ── fold maps ─────────────────────────────────────────────────────────────
    route = np.load(args.poolmap).astype(np.int64)
    assert len(route) == POOL, f"poolmap is {len(route):,}, expected {POOL:,}"
    train = np.where(keep, route, -1).astype(route.dtype)
    report["route_hist"] = np.bincount(route + 1, minlength=N_FOLDS + 1).tolist()
    report["train_hist"] = np.bincount(train + 1, minlength=N_FOLDS + 1).tolist()
    print(f"[folds] route (-1 first): {report['route_hist']}", flush=True)
    print(f"[folds] train (-1 first): {report['train_hist']}", flush=True)

    # Chromosome holdout: the oracle's folds are chromosome-based, so each chromosome
    # should sit in exactly one fold. A chromosome split across folds would mean a
    # genomic neighbourhood was both trained on and tested on.
    by_chr: dict[str, set] = defaultdict(set)
    for c, f in zip(chrom, route[:N_REF]):
        by_chr[str(c)].add(int(f))
    split = {c: sorted(v) for c, v in by_chr.items() if len(v) > 1}
    report["chrom_to_fold"] = {c: sorted(v) for c, v in sorted(by_chr.items())}
    report["chrom_split_across_folds"] = split
    print(f"[chrom] {len(by_chr)} chromosomes; split across folds: {split or 'none'}", flush=True)
    for c in ("7", "13", "19", "21", "X", "chr7", "chr13", "chr19", "chr21", "chrX"):
        if c in by_chr:
            print(f"    chr {c:<6} -> fold(s) {sorted(by_chr[c])}", flush=True)

    # Sequence overlap: the same 200-mer landing in two different folds is leakage that a
    # chromosome split does not catch (the SNV alt rows and the designed rows have no
    # coordinate). Measured, not assumed; it is a property of the shared fold map, so the
    # K562 and HepG2 ensembles carry exactly the same number.
    seen: dict[str, int] = {}
    cross = 0
    for i, s in enumerate(all_seqs):
        f = int(route[i])
        if f < 0:
            continue
        s = str(s).upper()
        prev = seen.get(s)
        if prev is None:
            seen[s] = f
        elif prev != f:
            cross += 1
    report["sequence_overlap"] = {
        "n_unique": len(seen),
        "rows_whose_sequence_also_occurs_in_another_fold": cross,
    }
    print(
        f"[overlap] {len(seen):,} unique sequences; {cross:,} rows share a sequence with "
        f"a DIFFERENT fold",
        flush=True,
    )

    # ── write ─────────────────────────────────────────────────────────────────
    np.save(args.out_dir / "all_labels.npy", lab.astype(np.float32))
    np.save(args.out_dir / "sknsh_lfcSE.npy", lse.astype(np.float32))
    np.save(args.out_dir / "poolmap_sknsh_train.npy", train)
    np.save(args.out_dir / "poolmap_sknsh_route.npy", route)
    np.save(args.out_dir / "pool_source.npy", src)
    # Rows the training script would choke on: it casts the label to float32 and trains on
    # it, so a NaN that survived the mask would poison a whole batch silently.
    assert np.all(_finite(lab[train >= 0])), "a NaN label survived into a training fold"
    (args.out_dir / "PROVENANCE.json").write_text(
        json.dumps(
            {
                "cell": "SKNSH",
                "source": (
                    f"rows [0:{N_REF}) = {args.table} SKNSH_log2FC/SKNSH_lfcSE in table order "
                    f"(sequence-verified against the pool); rows [{N_REF}:{N_REF + N_ALT}) = the "
                    "SNV-alt oligo's own Table S2 row, joined on IDs_alt and sequence-verified; "
                    f"rows [{N_REF + N_ALT}:{POOL}) = {args.ol46_sknsh} log2FoldChange joined on "
                    "ID to data/k562/test_sets/test_ood_designed_k562.tsv"
                ),
                "filter": (
                    f"Gosai: lfcSE <= {args.se_max} in all three cells for the Table S2 rows; "
                    "lfcSE <= {0} on its own measurement for the designed OL46 rows. Applied as "
                    "a fold id of -1 in poolmap_sknsh_train.npy, never as a deletion."
                ).format(args.se_max),
                "routing": (
                    "poolmap_sknsh_route.npy is the UNMASKED shared chromosome fold map. Every "
                    "pool row -- kept or filtered -- is scored out of fold by the single model "
                    "whose test fold it sits in, so the OOF column has ONE routing throughout."
                ),
                "n": POOL,
                "n_ref": N_REF,
                "n_alt": N_ALT,
                "n_ood": N_OOD,
                **report,
            },
            indent=2,
        )
    )
    print(f"\n[done] wrote {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
