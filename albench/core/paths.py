"""Where data assets live, resolved without hardcoding anyone's filesystem.

Every external asset (reference genome, motif PFMs, phylogenetic rates, oracle
weights) is declared once in ``ASSETS`` with three things: the environment variable
that overrides it, a default location relative to the data root, and -- crucially --
HOW TO OBTAIN IT. That last field is what turns a missing-file crash into an
instruction a new collaborator can act on without asking anyone.

Resolution order for any asset, first hit wins:

  1. an explicit path passed by the caller
  2. the asset's environment variable          (e.g. ALBENCH_HG38)
  3. ``paths.local.yaml`` at the repo root     (git-ignored, per-machine)
  4. ``<ALBENCH_DATA>/<default_relpath>``      (ALBENCH_DATA defaults to ./data)
  5. any of the asset's ``fallbacks``          (site-specific known locations)

Nothing in this module may contain a path that only exists on one machine, except
inside ``fallbacks`` -- which is explicitly the place for "it happens to be here on
the CSHL cluster" and is always optional.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _find_repo_root() -> Path:
    """Walk up until the directory that owns pyproject.toml.

    NOT a fixed parents[N]. This module started life at albench/paths.py where
    parents[1] was the repo root; moving it to albench/core/paths.py silently made
    parents[1] point at albench/ instead, so every repo-relative asset stopped
    resolving -- and because _load_pool() asks with required=False, the failure did
    not surface as "missing asset" but as a confusing "strategy needs a genomic pool
    but none was supplied" much later, after a scheduler had already run the job.
    Anchoring on a marker file makes the location of this module irrelevant.
    """
    here = Path(__file__).resolve()
    for d in here.parents:
        if (d / "pyproject.toml").is_file() and (d / "albench").is_dir():
            return d
    # Fall back to the historical layout rather than raising at import time.
    return here.parents[2] if len(here.parents) > 2 else here.parent


# Repo root derived by search, never hardcoded and never a fixed depth.
REPO_ROOT = _find_repo_root()


def data_root() -> Path:
    """Root for downloadable/derived data. Override with ALBENCH_DATA."""
    return Path(os.environ.get("ALBENCH_DATA", str(REPO_ROOT / "data"))).expanduser()


@dataclass(frozen=True)
class Asset:
    """One external file or directory the code may need."""

    key: str
    env_var: str
    default_relpath: str
    description: str
    how_to_get: str
    required_by: tuple[str, ...] = ()
    fallbacks: tuple[str, ...] = ()
    repo_relpaths: tuple[str, ...] = ()
    """Locations relative to the repo root. Several assets are produced by our own
    pipelines into ``outputs/`` rather than downloaded into ``data/``, so this is
    where a built-in-place artefact is found without any per-machine config."""
    is_dir: bool = False
    must_contain: tuple[str, ...] = ()
    """Filenames a directory asset must hold to count as the asset at all.

    Without this, "the directory exists and is non-empty" is the whole test, and a
    stale directory sitting at the default path shadows the real one further down the
    search order. That is not hypothetical: ``k562_test_sets`` resolved to a
    pre-oracle_v3 copy whose genomic set is a different 40,718 sequences, so anything
    scoring against it got r = 0.004 and looked like a broken model rather than the
    wrong file.
    """


ASSETS: dict[str, Asset] = {}


def _add(a: Asset) -> None:
    ASSETS[a.key] = a


_add(
    Asset(
        key="hg38",
        env_var="ALBENCH_HG38",
        default_relpath="reference/hg38.fa",
        description="hg38 reference FASTA (a .fai index beside it makes access fast)",
        how_to_get=(
            "wget https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.fa.gz\n"
            "        gunzip hg38.fa.gz && samtools faidx hg38.fa\n"
            "        (or: albench setup-data --asset hg38)"
        ),
        required_by=("encode_accessibility",),
        fallbacks=(
            "/grid/koo/home/dalin/ref/hg38.fa",
            "/grid/vakoc/home/toobian/Koo_Collab/hg38_genome.fa",
            "/grid/ngs/data/Elzar_Oxford/McCombie_Lab/hg38.fa",
        ),
    )
)

_add(
    Asset(
        key="jaspar_meme",
        env_var="ALBENCH_JASPAR_MEME",
        default_relpath="motifs/JASPAR2022_CORE_pfms.meme",
        description="JASPAR2022 CORE PFMs in MEME format",
        how_to_get=(
            "Download the CORE non-redundant vertebrate PFMs (MEME format) from\n"
            "        https://jaspar.elixir.no/downloads/  (or: albench setup-data "
            "--asset jaspar_meme)"
        ),
        required_by=("motif_planted_v2",),
        fallbacks=("/grid/koo/home/shared/cl_procap/annotations/JASPAR2022_CORE_pfms.meme",),
    )
)

_add(
    Asset(
        key="cisbp_meme",
        env_var="ALBENCH_CISBP_MEME",
        default_relpath="motifs/CISBP_human.meme",
        description=(
            "CIS-BP human PFMs in MEME format. Preferred over JASPAR for the motif "
            "vocabulary arms: far more comprehensive coverage of human TFs."
        ),
        how_to_get=(
            "Download the Homo sapiens bulk archive from http://cisbp.ccbr.utoronto.ca/\n"
            "        bulk_archive.php, then convert the PWM files to MEME format.\n"
            "        (or: albench setup-data --asset cisbp_meme)"
        ),
        required_by=("motif_planted_v2",),
    )
)

_add(
    Asset(
        key="zoonomia_rates",
        env_var="ALBENCH_ZOONOMIA_RATES",
        default_relpath="zoonomia/per_position_rates.npz",
        description=(
            "Per-position substitution rates across 241 mammals for cCRE regions, "
            "with matching sequences, phyloP and cCRE class"
        ),
        how_to_get=(
            "Built by scripts/build_zoonomia_rates.py from the Zoonomia 241-way\n"
            "        alignment. Ask Trevor for a copy of the built npz (~190 MB) if you\n"
            "        do not need to rebuild it."
        ),
        required_by=("phylogenetic_zoonomia",),
        repo_relpaths=("data/zoonomia/per_position_rates.npz",),
    )
)

_add(
    Asset(
        key="encode_peaks",
        env_var="ALBENCH_ENCODE_PEAKS",
        default_relpath="encode_accessibility",
        description="K562/HepG2 accessibility peaks and their shared/specific partition",
        how_to_get=(
            "Built by scripts/build_encode_partition.py from ENCODE DNase narrowPeak\n"
            "        accessions for K562 and HepG2."
        ),
        required_by=("encode_accessibility",),
        repo_relpaths=("data/encode_accessibility",),
        is_dir=True,
    )
)

_add(
    Asset(
        key="bg_cache",
        env_var="ALBENCH_BG_CACHE",
        default_relpath="chr_split_cache/chr_train_ref_only.npz",
        description=(
            "Genomic background pool used for planting, shuffling and mutating. "
            "Train-chromosome sequences only."
        ),
        how_to_get="Built by scripts/build_chr_split_cache.py from the K562 MPRA dataset.",
        required_by=("motif_planted_v2", "phylogenetic_zoonomia", "motif_shuffled"),
        repo_relpaths=("outputs/chr_split_cache/chr_train_ref_only.npz",),
    )
)

_add(
    Asset(
        key="tf_sets",
        env_var="ALBENCH_TF_SETS",
        default_relpath="motifs/tf_sets.yaml",
        description=(
            "Named TF sets used by the motif vocabulary arms: 'ct_enriched' (TFs "
            "active in K562/HepG2) and 'shared_core' (TFs whose preference is shared "
            "across cell types). A YAML mapping set-name -> list of gene symbols."
        ),
        how_to_get=(
            "Built by scripts/build_tf_sets.py from ENCODE TF ChIP-seq peak presence\n"
            "        in K562/HepG2 (preferred) or from public RNA-seq expression.\n"
            "        Only needed for vocab_subset=ct_enriched / shared_core; the\n"
            "        syntax_core arm needs no external data."
        ),
        required_by=("motif_ct_enriched", "motif_shared_core"),
    )
)

_add(
    Asset(
        key="oracle",
        env_var="ALBENCH_ORACLE_DIR",
        default_relpath="oracle/oracle_v3_s2",
        description=(
            "oracle_v3: the AlphaGenome-MPRA oracle ensemble (10 chromosome-fold models, held-out test Pearson 0.931) that labelled every "
            "pool, validation set and test set in the study. fold_0 .. fold_9/best_model/checkpoint plus its README.md."
        ),
        how_to_get=(
            "On the CSHL cluster: /grid/koo/home/shared/albench/oracle_v3_s2 (found automatically).\n"
            "        Elsewhere: copy that directory, then point ALBENCH_ORACLE_DIR at it. The labelling scripts\n"
            "        (scripts/label_pool.py, experiments/exp1_1_scaling.py) read the same directory from AG_S2_ORACLE_DIR,\n"
            "        so set both. Needs the `ag_weights` asset and alphagenome_ft installed."
        ),
        required_by=("labelling",),
        repo_relpaths=("outputs/oracle_v3/s2",),
        fallbacks=("/grid/koo/home/shared/albench/oracle_v3_s2",),
        is_dir=True,
    )
)

_add(
    Asset(
        key="k562_test_sets",
        env_var="ALBENCH_K562_TEST_SETS",
        default_relpath="k562/test_sets",
        description=(
            "The three test sets every number in the study is reported on, labelled by oracle_v3: genomic (held-out chr7/chr13 sequences, "
            "31,435), ood (designed out-of-distribution sequences) and random_32k (32,000 uniformly random sequences). One .npz per set "
            "(sequences, oracle_mean)."
        ),
        how_to_get=(
            "On the CSHL cluster: /grid/koo/home/shared/albench/data/test_sets (found automatically).\n"
            "        Elsewhere: copy that directory (about 8 MB)."
        ),
        required_by=("MenuEnsemble evaluation", "albench menu evaluate"),
        fallbacks=("/grid/koo/home/shared/albench/data/test_sets",),
        repo_relpaths=("data/k562/test_sets_ag_s2_chrsplit",),
        # All three sets, or it is not this asset. A pre-oracle_v3 directory survives at
        # the default path on several machines; it holds genomic and ood under the old
        # `oracle_labels` key and has no random_32k at all, so requiring the full set is
        # what makes resolution fall through to the stamped chr-split copy.
        must_contain=(
            "genomic_oracle.npz",
            "ood_oracle.npz",
            "random_32k_oracle.npz",
        ),
        is_dir=True,
    )
)

_add(
    Asset(
        key="ag_weights",
        env_var="ALPHAGENOME_WEIGHTS",
        default_relpath="alphagenome/alphagenome-jax-all_folds-v1",
        description=(
            "Public AlphaGenome JAX checkpoint (all folds), the backbone the MPRA "
            "oracle is fine-tuned from"
        ),
        how_to_get=(
            "Request access and download from\n"
            "        https://github.com/google-deepmind/alphagenome\n"
            "        then either set ALPHAGENOME_WEIGHTS to the extracted directory or\n"
            "        place it at <ALBENCH_DATA>/alphagenome/alphagenome-jax-all_folds-v1"
        ),
        required_by=("oracle training", "labelling"),
        fallbacks=(
            "/grid/wsbs/home_norepl/christen/alphagenome_weights/alphagenome-jax-all_folds-v1",
        ),
        is_dir=True,
    )
)


_add(
    Asset(
        key="zoonomia_alignment",
        env_var="ALBENCH_ZOONOMIA_H5",
        default_relpath="zoonomia/zoonomia_241.h5",
        description=(
            "Zoonomia 241-mammal alignment, chrN/seq (241, len) uint8 with row 0 = "
            "Homo_sapiens, plus chrN/phyloP and a species list. Source of the "
            "ORTHOLOG sequences, as distinct from zoonomia_rates which holds human "
            "sequences annotated with conservation derived from it."
        ),
        how_to_get=(
            "Built from the Zoonomia 241-way alignment. On the CSHL cluster it is "
            "already staged; elsewhere, point ALBENCH_ZOONOMIA_H5 at a copy."
        ),
        required_by=("zoonomia_orthologs",),
        fallbacks=("/grid/koo/home/shared/d3/data/zoonomia/zoonomia_241.h5",),
    )
)

_add(
    Asset(
        key="val_v0c",
        env_var="ALBENCH_VAL_V0C",
        default_relpath="val_variants/val_V0c.npz",
        description=(
            "Standard validation set ('V0c'): the 29,449 real chr19/21/X genomic sequences labelled by oracle_v3. It drives early "
            "stopping and the ensemble weights of every model in the study. Never train on it."
        ),
        how_to_get=(
            "On the CSHL cluster it is staged at /grid/koo/home/shared/albench/data/val_V0c.npz.\n"
            "        Elsewhere: copy that file (it is 1.7 MB)."
        ),
        required_by=("albench menu", "MenuEnsemble"),
        repo_relpaths=("outputs/val_variants/val_V0.npz",),
        fallbacks=("/grid/koo/home/shared/albench/data/val_V0c.npz",),
    )
)

_add(
    Asset(
        key="menu_ensembles",
        env_var="ALBENCH_MENU_ENSEMBLES",
        default_relpath="menu_ensembles",
        description=(
            "Trained menu ensembles with weights: genomic 10k and 30k (the starting points of the acquisition experiments), one "
            "directory per ensemble holding ensemble.json and members/*.pt. Load with MenuEnsemble.load."
        ),
        how_to_get=(
            "On the CSHL cluster: /grid/koo/home/shared/albench/ensembles (read-only for the lab).\n"
            "        Elsewhere: copy that directory, or retrain with `albench menu train` + `albench menu stack`."
        ),
        required_by=("MenuEnsemble.load",),
        fallbacks=("/grid/koo/home/shared/albench/ensembles",),
        is_dir=True,
    )
)


# ---------------------------------------------------------------------------
# Yeast. Until Dec 2026 not one asset here was yeast, so `albench doctor` was silent about
# the entire second half of the study and a missing yeast file surfaced as a bare
# FileNotFoundError from inside an argparse default. Every yeast path in the repo was either
# such a default (`data/yeast/train.txt`) or a literal in a scratchpad sbatch
# (`/grid/koo/home/christen/...`), which is unusable to anyone without that filesystem.

_add(
    Asset(
        key="yeast_train",
        env_var="ALBENCH_YEAST_TRAIN",
        default_relpath="yeast/train.txt",
        description=(
            "DREAM 2022 random-promoter training rows: 6,739,258 random 80-mers in the pTpA "
            "construct with their measured expression, one `sequence<TAB>expression` row each."
        ),
        how_to_get=(
            "Zenodo record 10633252 ('Random Promoter DREAM Challenge 2022'), file train.txt\n"
            "        (725 MB): https://zenodo.org/records/10633252\n"
            "        On the CSHL cluster it is already staged under data/yeast/ (which is "
            "git-ignored)."
        ),
        required_by=("yeast corpus building", "yeast oracle training"),
        repo_relpaths=("data/yeast/train.txt",),
        fallbacks=("/grid/wsbs/home_norepl/christen/ALBench-S2F/data/yeast/train.txt",),
    )
)

_add(
    Asset(
        key="yeast_val_raw",
        env_var="ALBENCH_YEAST_VAL_RAW",
        default_relpath="yeast/val.txt",
        description="DREAM 2022 validation rows, same format as yeast_train.",
        how_to_get=(
            "Zenodo record 10633252, file val.txt (81 MB): https://zenodo.org/records/10633252"
        ),
        required_by=("yeast validation set",),
        repo_relpaths=("data/yeast/val.txt",),
        fallbacks=("/grid/wsbs/home_norepl/christen/ALBench-S2F/data/yeast/val.txt",),
    )
)

_add(
    Asset(
        key="yeast_test",
        env_var="ALBENCH_YEAST_TEST",
        default_relpath="yeast/filtered_test_data_with_MAUDE_expression.txt",
        description=(
            "The 71,103-sequence DREAM 2022 test set with MAUDE expression. Every yeast number "
            "in the study -- oracle and student -- is reported on these measured labels."
        ),
        how_to_get=(
            "Zenodo record 10633252, file filtered_test_data_with_MAUDE_expression.txt (9 MB):\n"
            "        https://zenodo.org/records/10633252"
        ),
        required_by=("yeast eval panel",),
        repo_relpaths=("data/yeast/filtered_test_data_with_MAUDE_expression.txt",),
        fallbacks=(
            "/grid/wsbs/home_norepl/christen/ALBench-S2F/data/yeast/"
            "filtered_test_data_with_MAUDE_expression.txt",
        ),
    )
)

_add(
    Asset(
        key="yeast_eval_classes",
        env_var="ALBENCH_YEAST_EVAL_CLASSES",
        default_relpath="yeast/eval_classes_v2.npz",
        description=(
            "Class map over the DREAM test set (random / native_genomic / high_expression / "
            "low_expression / challenging / snv / motif_perturbation / motif_tiling) plus a "
            "pair-preserving 10-fold assignment. This IS the yeast eval panel."
        ),
        how_to_get=(
            "Built by `python scripts/build_yeast_eval_classes.py` from yeast_test and the\n"
            "        test_subset_ids/ CSVs of Zenodo 10633252 (test_subset_ids.tar.gz). Takes "
            "under a minute on CPU."
        ),
        required_by=("albench.yeast.data.load_eval_panel", "scripts/yeast/bench33_yeast.py"),
        repo_relpaths=("data/yeast/eval_classes_v2.npz",),
        fallbacks=("/grid/wsbs/home_norepl/christen/ALBench-S2F/data/yeast/eval_classes_v2.npz",),
    )
)

_add(
    Asset(
        key="yeast_oracle",
        env_var="ALBENCH_YEAST_ORACLE_DIR",
        default_relpath="yeast/oracle_dream_rnn_ye43",
        description=(
            "The yeast DREAM-RNN oracle: the ye43 rebuild, 10 folds x 12 epochs, "
            "reverse-complement channel wired correctly, ensemble Pearson r 0.9647 on the "
            "71,103 held-out DREAM test sequences. The ONLY competent yeast oracle -- the "
            "AlphaGenome yeast oracle reaches r 0.61 on the same data and is not a second "
            "opinion."
        ),
        how_to_get=(
            "On the CSHL cluster: outputs/yeast_prod/fold_*_e12_prod/best_model.pt (found\n"
            "        automatically). Elsewhere: copy that directory, or retrain with\n"
            "        scripts/pipelines/yeast_oracle.sh (needs yeast_train and a GPU).\n"
            "        Only needed to LABEL new sequences; a corpus built from measured DREAM\n"
            "        rows needs no oracle at all.\n"
            "        Note the fold directories are named fold_Nfold_N_e12_prod -- a doubled\n"
            "        prefix from the training launcher. The loader's glob matches it, so it\n"
            "        is a cosmetic bug, but it is why there is no must_contain here."
        ),
        required_by=("scripts/build_pool.py --task yeast",),
        repo_relpaths=("outputs/yeast_prod",),
        fallbacks=("/grid/wsbs/home_norepl/christen/ALBench-S2F/outputs/yeast_prod",),
        is_dir=True,
    )
)

_add(
    Asset(
        key="yeast_val_cache",
        env_var="ALBENCH_YEAST_VAL_CACHE",
        default_relpath="yeast/corpus/val_dream20k.npz",
        description=(
            "The SINGLE-CONDITION yeast validation set: 20,000 held-out DREAM 2022 validation "
            "rows (glucose) with measured labels, ONE label column, disjoint from every corpus "
            "and from the eval panel. It goes with the single-condition `random_d*` corpora. "
            "The study's default is the two-condition pair, whose validation set is "
            "yeast_pair_val_cache; these two are told apart by COLUMN COUNT, and a run that "
            "mixes them is refused rather than reshaped."
        ),
        how_to_get=(
            "Built by `python scripts/yeast/build_yeast_corpus.py --what val` from "
            "yeast_val_raw.\n"
            "        CPU only, under a minute."
        ),
        required_by=(
            "albench.arch_search.arch_autoresearch --task yeast, on a single-condition corpus",
        ),
        repo_relpaths=("outputs/yeast_corpus/val_dream20k.npz",),
        fallbacks=(
            "/grid/wsbs/home_norepl/christen/ALBench-S2F/outputs/yeast_corpus/val_dream20k.npz",
        ),
    )
)

_add(
    Asset(
        key="yeast_pair_val_cache",
        env_var="ALBENCH_YEAST_PAIR_VAL_CACHE",
        default_relpath="yeast/corpus/val_glugly20k.npz",
        # WHY THIS EXISTS. Until 2026-12-24 there was no two-condition yeast validation set,
        # and the handoff's start-here command therefore paired a (600000,) single-condition
        # corpus with a (20000,) single-condition validation set: the architecture search
        # optimised single-condition students and could not select on the contrast objective
        # at all. This is the same shape mismatch that silently killed multi-condition on the
        # human side for a week -- training got 2 label columns, validation returned 1, and
        # the error named only the validation set's size.
        description=(
            "THE DEFAULT yeast validation set: 20,000 held-out glucose/glycerol rows with "
            "TWO measured label columns, carved from the tail of the same shuffled de Boer "
            "pool the pair corpora come from, so no pair corpus at any size can contain one "
            "of them. Audited at 0 exact and 0 one-substitution overlaps against the corpora, "
            "the DREAM eval panel and the DREAM validation set. This is what makes the "
            "contrast endpoint (r2_diff x var(diff)) selectable."
        ),
        how_to_get=(
            "Built together with the pair corpora by\n"
            "        `python scripts/yeast/build_yeast_corpus.py --what pair` from\n"
            "        yeast_deboer_conditions/pair_GluGly.tsv. CPU only, a few minutes; the\n"
            "        same command writes pair_GluGly_d*.npz and asserts the split is\n"
            "        disjoint exactly and one substitution out."
        ),
        required_by=(
            "albench.arch_search.arch_autoresearch --task yeast (two-condition, the default)",
            "scripts/yeast/bench33_yeast.py",
        ),
        repo_relpaths=("outputs/yeast_corpus/val_glugly20k.npz",),
        fallbacks=(
            "/grid/wsbs/home_norepl/christen/ALBench-S2F/outputs/yeast_corpus/val_glugly20k.npz",
        ),
    )
)

_add(
    Asset(
        key="yeast_corpus",
        env_var="ALBENCH_YEAST_CORPUS",
        default_relpath="yeast/corpus",
        description=(
            "Nested yeast training corpora, one .npz per strategy and size "
            "(`{strategy}_d{D}.npz`). Nested means every size is a prefix of the next, so a "
            "size comparison varies only the amount of data. THE DEFAULT FAMILY IS "
            "`pair_GluGly` -- two measured label columns, glucose and glycerol, stamped "
            "`deboer_measured` (GEO GSE104878) -- because that is the setting the real "
            "experiments run in. The single-condition `random` family (one column, stamped "
            "`dream_measured`, Zenodo 10633252) is kept and supported: it is the right thing "
            "for pretraining and for comparison with the published DREAM challenge, but it "
            "cannot be selected on the contrast objective and is not the default."
        ),
        how_to_get=(
            "Two-condition (the default):\n"
            "          `python scripts/yeast/build_yeast_corpus.py --what pair` from\n"
            "          yeast_deboer_conditions; it also writes yeast_pair_val_cache.\n"
            "        Single-condition:\n"
            "          `python scripts/yeast/build_yeast_corpus.py --what pool` from "
            "yeast_train.\n"
            "        Both are measured labels and CPU-only. Generated reservoirs instead go\n"
            "        through scripts/build_pool.py --task yeast --oracle dream_rnn\n"
            "        --oracle-id yeast_dream_rnn_ye43_10fold (needs a GPU and yeast_oracle)."
        ),
        required_by=("scripts/yeast/bench33_yeast.py", "the yeast architecture search"),
        repo_relpaths=("outputs/yeast_corpus",),
        fallbacks=("/grid/wsbs/home_norepl/christen/ALBench-S2F/outputs/yeast_corpus",),
        is_dir=True,
    )
)

_add(
    Asset(
        key="yeast_deboer_conditions",
        env_var="ALBENCH_YEAST_DEBOER",
        default_relpath="yeast/deboer_conditions",
        description=(
            "de Boer GPRA pTpA library measured in three carbon sources, and the sequence-wise "
            "joins of pairs of them (pair_GluGly.tsv, 1,013,124 rows of "
            "`sequence<TAB>glucose<TAB>glycerol`). The source of the two-condition target; "
            "glucose/glycerol is the pair the study uses."
        ),
        how_to_get=(
            "GEO series GSE104878 (de Boer et al., Nat Biotechnol 38:56-65, 2020). The three\n"
            "        per-condition files are, byte for byte:\n"
            "          Glu.txt.gz = GSE104878_20160609_average_promoter_ELs_per_seq_pTpA_ALL."
            "shuffled.txt.gz\n"
            "          Gly.txt.gz = GSE104878_20161024_average_promoter_ELs_per_seq_3p1E7_Gly_"
            "ALL.shuffled.txt.gz\n"
            "          Gal.txt.gz = GSE104878_20161024_average_promoter_ELs_per_seq_3p1E7_Gal_"
            "ALL.shuffled.txt.gz\n"
            "        from https://ftp.ncbi.nlm.nih.gov/geo/series/GSE104nnn/GSE104878/suppl/\n"
            "        The pair_*.tsv files are inner joins on sequence; rebuild with\n"
            "        scripts/yeast/build_condition_pair.py.\n"
            "        On the CSHL cluster: /grid/koo/home/christen/nov25_extra/yeast_deboer."
        ),
        required_by=("the two-condition (glucose/glycerol) arm",),
        fallbacks=("/grid/koo/home/christen/nov25_extra/yeast_deboer",),
        is_dir=True,
    )
)


def _usable(p: Path, asset: Asset) -> bool:
    """Exists AND has content.

    An empty file counts as missing. A build step that fails partway can leave a
    zero-byte artefact behind, and reporting that as present is worse than reporting
    it absent -- the failure then surfaces much later, as a confusing parse error.
    """
    if not p.exists():
        return False
    if asset.is_dir:
        if not (p.is_dir() and any(p.iterdir())):
            return False
        return all(
            (p / name).exists() and (p / name).stat().st_size > 0 for name in asset.must_contain
        )
    return p.stat().st_size > 0


class MissingAsset(FileNotFoundError):
    """Raised with instructions rather than just a path."""


def resolve(key: str, explicit: str | Path | None = None, *, required: bool = True) -> Path | None:
    """Resolve an asset to a concrete path. See module docstring for the order.

    Raises:
        MissingAsset: if ``required`` and nothing resolved, with instructions.
    """
    if key not in ASSETS:
        raise KeyError(f"Unknown asset {key!r}. Known: {sorted(ASSETS)}")
    asset = ASSETS[key]

    if explicit:
        p = Path(explicit).expanduser()
        if p.exists():
            return p
        raise MissingAsset(f"{key}: explicitly given path does not exist: {p}")

    env = os.environ.get(asset.env_var)
    if env:
        p = Path(env).expanduser()
        if p.exists():
            return p
        raise MissingAsset(f"{key}: {asset.env_var}={env} does not exist")

    for p in (_local_overrides().get(key), data_root() / asset.default_relpath):
        if p and _usable(Path(p).expanduser(), asset):
            return Path(p).expanduser()

    for rel in asset.repo_relpaths:
        p = REPO_ROOT / rel
        if _usable(p, asset):
            return p

    for fb in asset.fallbacks:
        p = Path(fb)
        if _usable(p, asset) and os.access(p, os.R_OK):
            return p

    if not required:
        return None
    # Name the requirement when there is one: the most confusing way to fail here is for a
    # directory to be sitting right at the default path and still not count as the asset.
    needs = f"  must contain : {', '.join(asset.must_contain)}\n" if asset.must_contain else ""
    raise MissingAsset(
        f"\nMissing required asset: {key}\n"
        f"  what it is   : {asset.description}\n"
        f"  needed by    : {', '.join(asset.required_by) or 'various'}\n"
        f"  looked in    : ${asset.env_var}, paths.local.yaml, "
        f"{data_root() / asset.default_relpath}\n"
        f"{needs}"
        f"  how to get it: {asset.how_to_get}\n"
        f"\nRun `albench doctor` to see the status of every asset at once.\n"
    )


def _local_overrides() -> dict[str, str]:
    """Per-machine overrides from paths.local.yaml at the repo root (git-ignored)."""
    f = REPO_ROOT / "paths.local.yaml"
    if not f.exists():
        return {}
    try:
        import yaml

        return yaml.safe_load(f.read_text()) or {}
    except Exception:
        return {}


def status() -> list[tuple[str, bool, str]]:
    """(key, present, resolved-path-or-reason) for every asset. Powers `albench doctor`."""
    out = []
    for key in sorted(ASSETS):
        try:
            p = resolve(key, required=False)
        except MissingAsset as e:
            out.append((key, False, str(e).strip().splitlines()[0]))
            continue
        out.append((key, p is not None, str(p) if p else "not found"))
    return out
