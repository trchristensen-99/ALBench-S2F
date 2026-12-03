# Gosai et al. episomal MPRA — MEASURED (experimental) labels

Everything in this directory is **real measured activity in log2FC**, not oracle predictions.
Assembled 2026-12-02 by christen, from the Tewhey lab public data plus the ALBench extracts.

| file | rows | size | cells measured |
|---|---|---|---|
| `DATA-Table_S2__MPRA_dataset.txt` | 798,064 | 280.2 MB | K562, HepG2, SKNSH |
| `test_chr7_13_all.tsv` | 66,712 | 24.6 MB | K562, HepG2, SKNSH |
| `val_chr19_21_X.tsv` | 62,406 | 23.1 MB | K562, HepG2, SKNSH |
| `cre_sequences.tsv` | 14,086 | 5.1 MB | K562, HepG2, SKNSH |
| `test_ood_designed_k562.tsv` | 22,962 | 6.8 MB | **K562 only** |
| `test_snv_pairs.tsv` | 45,543 | 25.9 MB | K562, as ref/alt pairs |

All files except the SNV pairs carry a `sequence` column plus `*_log2FC` / `*_lfcSE` per
measured cell. `test_snv_pairs.tsv` is wide instead: `sequence_ref` / `sequence_alt`.

## What each file is

**`DATA-Table_S2__MPRA_dataset.txt`** — the canonical table: 798,064 **natural** sequences
(GTEx / UKBB / CRE) with K562, HepG2 and SKNSH log2FC and standard errors. This is the
superset the chromosome-split and CRE files below are drawn from.
Source: `https://storage.googleapis.com/tewhey-public-data/CODA_resources/Table_S2__MPRA_dataset.txt`

**`test_chr7_13_all.tsv`** / **`val_chr19_21_X.tsv`** — the ALBench holdout splits, all three
cells. chr7 + chr13 = TEST, chr19 + chr21 + chrX = VALIDATION. These are subsets of Table S2,
included because the split definition is what makes results comparable across people.

**`cre_sequences.tsv`** — the 14,086 CRE-class sequences, all three cells. Subset of Table S2.

**`test_ood_designed_k562.tsv`** — the 22,962 CODA-**designed** high-activity sequences, with
columns `ID, sequence, method, target_cell, K562_log2FC, K562_lfcSE`.

> These are **not** in Table S2 — checked by sequence, 0 of the first 2,000 matched — so this
> file is the only copy of their measured labels we hold. It is **K562 only**: every row is
> `target_cell=k562` and there is no HepG2 or SKNSH column. Its `K562_log2FC` matches the
> `true_label` stored in our `ood_oracle.npz` exactly (r = 1.000000, max abs diff 4.7e-07).

**`test_snv_pairs.tsv`** — 45,543 reference/alternate SNV pairs. One row per pair, columns
`pair_key, IDs_ref, sequence_ref, K562_log2FC_ref, K562_lfcSE_ref, IDs_alt, sequence_alt,
K562_log2FC_alt, K562_lfcSE_alt, delta_log2FC`. Note there is **no plain `sequence` column** —
the two alleles sit side by side. K562 only. The *pairing* is the value here; the individual
sequences may also appear in Table S2.

## Caveats worth reading before using these

- Only the **designed set** and the **SNV pairing** are genuinely additional to Table S2. The
  chromosome-split and CRE files are curated subsets of it.
- There are **no measured HepG2 or SKNSH values for the designed sequences.** The
  HepG2-optimised counterpart set is a separate supplementary file we do not currently have.
  Any HepG2 number you have seen for designed sequences is an oracle prediction, not a
  measurement.
- ALBench chromosome holdouts: **chr7/chr13 = test, chr19/21/X = validation.** Anything trained
  on these sequences must exclude those chromosomes.
- `lfcSE` is the per-sequence standard error. For a cross-cell difference the combined error is
  `sqrt(SE_a^2 + SE_b^2)`; the median of that for K562−HepG2 over Table S2 is 0.260, which is
  the scale any "cell-type-specific" threshold should be judged against.
