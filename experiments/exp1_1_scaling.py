#!/usr/bin/env python
"""Experiment 1.1: Reservoir sampling scaling laws.

For each (reservoir strategy x training size), generates sequences using the
reservoir, labels them with the oracle, trains a student with HP sweep, and
evaluates on the oracle-labeled test panel.

Usage::

    # Single run
    uv run python experiments/exp1_1_scaling.py \\
        --task yeast --student dream_rnn --reservoir random

    # All Phase 1 reservoirs
    uv run python experiments/exp1_1_scaling.py \\
        --task yeast --student dream_rnn \\
        --reservoir random genomic prm_5pct

    # Override training sizes
    uv run python experiments/exp1_1_scaling.py \\
        --task k562 --student dream_rnn --reservoir random \\
        --training-sizes 1000 5000 10000

    # Quick smoke test (1 HP config, 1 replicate, 1 size)
    uv run python experiments/exp1_1_scaling.py \\
        --task yeast --student dream_rnn --reservoir random \\
        --training-sizes 1000 --n-replicates 1 --no-hp-sweep
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import os
import sys
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from albench.model import SequenceModel  # noqa: E402
from experiments.test_set_guards import assert_label_cache_oracle  # noqa: E402


def _ag_weights_path() -> str:
    """AlphaGenome checkpoint directory, resolved through albench.paths.

    Never a literal: the location differs per machine, so it comes from
    ALPHAGENOME_WEIGHTS, paths.local.yaml, <ALBENCH_DATA>/alphagenome/... or a
    site fallback, in that order. Missing weights raise with download instructions
    instead of failing later inside the model loader.
    """
    from albench.paths import resolve

    return str(resolve("ag_weights"))


logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Oracle inference chunk size. Default 128 is tuned for H100 80GB; set
# AG_ORACLE_CHUNK smaller (e.g. 32) when labeling on a V100 32GB to avoid OOM.
ORACLE_CHUNK = int(os.environ.get("AG_ORACLE_CHUNK", "128"))

DEFAULT_TRAINING_SIZES = [1000, 5000, 10000, 20000, 50000, 100000, 200000, 500000]

LEGNET_ARCH_VARIANTS = {
    "narrow": [128, 128, 64, 64, 32, 32, 16, 16],  # ~500K params
    "default": [256, 256, 128, 128, 64, 64, 32, 32],  # ~2.6M params
    "wide": [512, 512, 256, 256, 128, 128, 64, 64],  # ~10M params
}

HP_GRIDS = {
    "dream_rnn": {
        "learning_rate": [0.005],
        "batch_size": [128, 512],
    },
    "dream_cnn": {
        "learning_rate": [0.005],
        "batch_size": [512, 1024],
    },
    "dream_attn": {
        "learning_rate": [0.0003, 0.001],
        "batch_size": [64, 128],
    },
    "legnet": {
        "learning_rate": [0.005, 0.001],
        "batch_size": [512, 1024],
    },
    "alphagenome_k562_s1": {
        "learning_rate": [3e-4, 1e-3],
        "batch_size": [128, 256],
    },
    "alphagenome_k562_s1_multitask": {
        "learning_rate": [3e-4, 1e-3],
        "batch_size": [128, 256],
    },
    "alphagenome_yeast_s1": {
        "learning_rate": [3e-4, 1e-3],
        "batch_size": [128, 256],
    },
    # S2: joint encoder + head fine-tuning (encoder_lr is the encoder LR;
    # head LR is fixed at 1e-3 based on Exp 0 s2c results)
    "alphagenome_k562_s2": {
        "learning_rate": [1e-4],  # encoder LR (head_lr=1e-3 fixed)
        "batch_size": [128],
    },
    "alphagenome_yeast_s2": {
        "learning_rate": [1e-4, 5e-5],
        "batch_size": [64, 128],
    },
}

# For large training sizes (n >= LARGE_N_THRESHOLD), use only the fastest HP
# configs to stay within SLURM time limits. These keep the largest batch size
# from the full grid so epoch time is minimized, while still covering the LR
# range.  Falls back to full HP_GRIDS when the student isn't listed here.
LARGE_N_THRESHOLD = 100_000

HP_GRIDS_LARGE_N = {
    "dream_rnn": {
        "learning_rate": [0.005],
        "batch_size": [128],  # bs=128 is best from grid search
    },
    "dream_cnn": {
        "learning_rate": [0.005],
        "batch_size": [1024],
    },
    "dream_attn": {
        "learning_rate": [0.0003],
        "batch_size": [128],
    },
    "legnet": {
        "learning_rate": [0.005],
        "batch_size": [1024],
    },
    "alphagenome_k562_s1": {
        "learning_rate": [3e-4, 1e-3],
        "batch_size": [256],  # drop bs=128
    },
    "alphagenome_k562_s1_multitask": {
        "learning_rate": [3e-4, 1e-3],
        "batch_size": [256],
    },
    "alphagenome_yeast_s1": {
        "learning_rate": [3e-4, 1e-3],
        "batch_size": [256],
    },
}

# S2 config: which encoder blocks to unfreeze
# Matches the proven s2c config used by train_stage2_k562_hashfrag.py for
# outputs/oracle_full_856k/s2/* — achieved mean OOD=0.7724 across 10 folds.
# Unfreezing all [0..5] blocks gives marginally better in_dist (+0.005) but
# tanks OOD by ~0.07 due to encoder over-specialization.

# Yeast AlphaGenome input window. The true pTpA construct is only ~223bp, so the
# historical 384 leaves ~42% of every input fabricated. Env-overridable so the
# window-size screen can sweep it without editing code.
YEAST_WINDOW = int(os.environ.get("ALBENCH_YEAST_WINDOW", "384"))

S2_CONFIG = {
    "k562": {
        "unfreeze_blocks": [4, 5],  # top 2 downres blocks only (~41.5M of 90M params)
        "head_lr": 1e-3,
        "weight_decay": 1e-6,
        "max_shift": 15,
        "epochs": 30,
        "early_stop_patience": 7,
        "warmup_epochs": 3,  # head-only warmup before unfreezing encoder
    },
    "yeast": {
        "unfreeze_blocks": [0, 1, 2, 3, 4, 5],  # unfreeze all 6 downres blocks for yeast
        "head_lr": 1e-3,
        "weight_decay": 1e-6,
        "max_shift": 0,  # no shift aug for yeast (80bp is the full region)
        "epochs": 50,
        "early_stop_patience": 10,
        "warmup_epochs": 5,  # longer warmup since more blocks unfrozen
    },
}

TASK_CONFIGS = {
    "k562": {
        "sequence_length": 200,
        "input_channels": 5,
        "task_mode": "k562",
        "random_region_length": 200,
        "data_root": "data/k562",
        "test_set_dir": "data/k562/test_sets",
    },
    "yeast": {
        "sequence_length": 150,
        "input_channels": 6,
        "task_mode": "yeast",
        "random_region_length": 80,
        "data_root": "data/yeast",
        "test_set_dir": "data/yeast/test_sets",
    },
}


@dataclass
class RunResult:
    """Result of one (reservoir, size, HP, seed) training run."""

    reservoir: str
    task: str
    student: str
    n_train: int
    hp_config: dict
    seed: int
    val_pearson_r: float
    test_metrics: dict
    wall_seconds: float
    output_dir: str
    # Stopping diagnostics (max across ensemble members): epochs_trained tells if the
    # epoch budget was hit; best_epoch tells where val peaked. None if unavailable.
    best_epoch: int | None = None
    epochs_trained: int | None = None


def _extract_epoch_stats(student) -> tuple[int | None, int | None]:
    """Pull (best_epoch, epochs_trained) from a trained student's per-member histories.

    Returns the max over ensemble members so a partially-converged member doesn't hide
    the fact that some member ran to the budget. None when histories are unavailable
    (e.g. AG_S1 linear-probe students that don't expose epoch curves)."""
    histories = getattr(student, "histories", None)
    if not histories:
        return None, None
    best = [h["best_epoch"] for h in histories if isinstance(h, dict) and "best_epoch" in h]
    trained = [
        h["epochs_trained"] for h in histories if isinstance(h, dict) and "epochs_trained" in h
    ]
    return (max(best) if best else None, max(trained) if trained else None)


# ---------------------------------------------------------------------------
# Reservoir instantiation
# ---------------------------------------------------------------------------


def _load_reservoir(name: str, seed: int):
    """Load a reservoir sampler config and instantiate."""
    cfg_path = REPO / "configs" / "reservoir" / f"{name}.yaml"
    if not cfg_path.exists():
        raise FileNotFoundError(f"No reservoir config: {cfg_path}")
    cfg = yaml.safe_load(cfg_path.read_text())

    target = cfg.pop("_target_")
    # Replace ${seed} placeholder
    for k, v in cfg.items():
        if v == "${seed}":
            cfg[k] = seed

    # Import and instantiate
    parts = target.rsplit(".", 1)
    mod = __import__(parts[0], fromlist=[parts[1]])
    cls = getattr(mod, parts[1])
    return cls(**cfg)


CELL_LINE_LABEL_COLUMNS = {
    "k562": "K562_log2FC",
    "hepg2": "HepG2_log2FC",
    "sknsh": "SKNSH_log2FC",
}


def _load_pool_sequences(
    task: str,
    cell_line: str | None = None,
    chr_split: bool = False,
    include_alt_alleles: bool = False,
    duplication_cutoff: float | None = None,
) -> tuple[list[str], np.ndarray | None]:
    """Load genomic pool sequences for the task.

    Args:
        task: ``"k562"`` or ``"yeast"``.
        cell_line: Override label column for K562 data.  One of
            ``"k562"`` (default), ``"hepg2"``, or ``"sknsh"``.
        duplication_cutoff: If set, duplicate training sequences with label >= cutoff.
    """
    if task == "k562":
        from data.k562 import K562Dataset

        label_column = CELL_LINE_LABEL_COLUMNS.get(cell_line or "k562", "K562_log2FC")
        ds = K562Dataset(
            data_path=str(REPO / "data" / "k562"),
            split="train",
            label_column=label_column,
            include_alt_alleles=include_alt_alleles,
            duplication_cutoff=duplication_cutoff,
        )
        return list(ds.sequences), ds.labels.astype(np.float32)
    else:
        from data.yeast import YeastDataset

        ds = YeastDataset(
            data_path=str(REPO / "data" / "yeast"),
            split="train",
            context_mode="dream150",
        )
        return list(ds.sequences), ds.labels.astype(np.float32)


def _evaluate_ground_truth_test(
    student: Any,
    cell_line: str | None,
    evaluate_predictions_fn: Any,
    chr_split: bool = False,
    include_alt_alleles: bool = False,
) -> dict[str, dict[str, float]]:
    """Evaluate student on K562Dataset test split with the specified cell line labels.

    Used when oracle_type='ground_truth' so we evaluate against real experimental
    measurements rather than oracle-generated NPZ files.

    Evaluates in-dist (hashFrag test split), SNV pairs, and OOD designed sequences
    when the corresponding TSV files exist.
    """
    import pandas as pd

    from data.k562 import K562Dataset

    cell = cell_line or "k562"
    label_column = CELL_LINE_LABEL_COLUMNS.get(cell, "K562_log2FC")
    batch_size = 4096
    metrics: dict[str, dict[str, float]] = {}

    def _predict_batched(sequences: list[str]) -> np.ndarray:
        preds_list = []
        for i in range(0, len(sequences), batch_size):
            preds_list.append(student.predict(sequences[i : i + batch_size]))
        return np.concatenate(preds_list)

    # In-distribution: K562Dataset test split
    try:
        ds = K562Dataset(
            data_path=str(REPO / "data" / "k562"),
            split="test",
            label_column=label_column,
            include_alt_alleles=include_alt_alleles,
        )
        sequences = list(ds.sequences)
        labels = ds.labels.astype(np.float32)
        n_finite = int(np.isfinite(labels).sum())
        logger.info(
            f"Ground-truth test: {len(sequences)} sequences, "
            f"{n_finite} finite labels for {label_column}"
        )
        preds = _predict_batched(sequences)
        metrics["in_dist"] = evaluate_predictions_fn(preds, labels)
        logger.info(f"In-dist test metrics: {metrics['in_dist']}")
    except Exception as e:
        logger.error(f"In-dist ground-truth test evaluation failed: {e}")
        logger.error(traceback.format_exc())

    # SNV pairs (TSV file, if it exists)
    # Check cell-specific dir first, then fall back to K562 dir
    test_dir = REPO / "data" / "k562" / "test_sets"
    cell_test_dir = REPO / "data" / cell / "test_sets"
    # Prefer chr-split SNV file (test_snv_pairs.tsv, already filtered to chr 7+13)
    # when chr_split=True. Falls back to hashfrag file if unavailable.
    if chr_split:
        snv_path = cell_test_dir / "test_snv_pairs.tsv"
        if not snv_path.exists():
            snv_path = test_dir / "test_snv_pairs.tsv"
    else:
        snv_path = cell_test_dir / "test_snv_pairs_hashfrag.tsv"
        if not snv_path.exists():
            snv_path = test_dir / "test_snv_pairs_hashfrag.tsv"
    if snv_path.exists():
        try:
            snv_df = pd.read_csv(snv_path, sep="\t")
            # For chr-split, ensure chr 7+13 only (file should already be filtered)
            if chr_split and "IDs_ref" in snv_df.columns:
                test_chrs = {"7", "13", "chr7", "chr13"}
                chroms = snv_df["IDs_ref"].str.split(":", expand=True)[0]
                chr_mask = chroms.isin(test_chrs)
                n_before = len(snv_df)
                snv_df = snv_df[chr_mask].reset_index(drop=True)
                logger.info(
                    f"Chr-split SNV filter: {n_before} -> {len(snv_df)} (kept chr7+13 only)"
                )
            ref_preds = _predict_batched(snv_df["sequence_ref"].tolist())
            alt_preds = _predict_batched(snv_df["sequence_alt"].tolist())
            # Try cell-specific alt column, then K562 fallback (only for K562 cell)
            alt_col = f"{label_column}_alt"
            if alt_col not in snv_df.columns and cell == "k562":
                alt_col = "K562_log2FC_alt"
            if alt_col in snv_df.columns:
                alt_true = snv_df[alt_col].to_numpy(dtype=np.float32)
                mask = np.isfinite(alt_true)
                if mask.sum() > 0:
                    metrics["snv_abs"] = evaluate_predictions_fn(alt_preds[mask], alt_true[mask])
                    logger.info(f"SNV abs: {mask.sum()}/{len(mask)} finite labels for {alt_col}")
            else:
                logger.warning(f"SNV alt column {alt_col} not found in {snv_path.name}")
            delta_pred = alt_preds - ref_preds
            delta_col = f"delta_{label_column}"
            if delta_col not in snv_df.columns and cell == "k562":
                delta_col = "delta_log2FC"
            if delta_col in snv_df.columns:
                delta_true = snv_df[delta_col].to_numpy(dtype=np.float32)
                mask = np.isfinite(delta_true)
                if mask.sum() > 0:
                    metrics["snv_delta"] = evaluate_predictions_fn(
                        delta_pred[mask], delta_true[mask]
                    )
            else:
                logger.warning(f"SNV delta column {delta_col} not found in {snv_path.name}")
        except Exception as e:
            logger.warning(f"SNV evaluation failed: {e}")
            logger.warning(traceback.format_exc())

    # OOD designed sequences (TSV file, if it exists)
    # Check cell-specific OOD file first, then K562 fallback only if labels match
    ood_path = cell_test_dir / f"test_ood_designed_{cell}.tsv"
    if not ood_path.exists():
        ood_path = test_dir / f"test_ood_designed_{cell}.tsv"
    if not ood_path.exists() and cell == "k562":
        ood_path = test_dir / "test_ood_designed_k562.tsv"
    if ood_path.exists():
        try:
            ood_df = pd.read_csv(ood_path, sep="\t")
            if label_column in ood_df.columns:
                ood_true_col = label_column
            elif cell == "k562" and "K562_log2FC" in ood_df.columns:
                ood_true_col = "K562_log2FC"
            else:
                ood_true_col = None
                logger.warning(
                    f"OOD file {ood_path.name} has no {label_column} column — "
                    f"skipping OOD eval for {cell}"
                )
            if ood_true_col is not None:
                ood_preds = _predict_batched(ood_df["sequence"].tolist())
                ood_true = ood_df[ood_true_col].to_numpy(dtype=np.float32)
                mask = np.isfinite(ood_true)
                if mask.sum() > 0:
                    metrics["ood"] = evaluate_predictions_fn(ood_preds[mask], ood_true[mask])
        except Exception as e:
            logger.warning(f"OOD evaluation failed: {e}")
            logger.warning(traceback.format_exc())

    return metrics


# ---------------------------------------------------------------------------
# Oracle
# ---------------------------------------------------------------------------


def _load_oracle(task: str, oracle_type: str = "default") -> SequenceModel:
    """Load the oracle ensemble for labeling.

    Args:
        task: ``"k562"`` or ``"yeast"``.
        oracle_type: ``"default"``, ``"ag"``, or ``"dream_rnn"``.
            - ``"default"``: AG oracle for K562, DREAM-RNN for yeast.
            - ``"ag"``: AlphaGenome oracle (K562 only).
            - ``"dream_rnn"``: DREAM-RNN oracle.
    """
    if oracle_type == "default":
        oracle_type = "ag" if task == "k562" else "dream_rnn"

    loaders = {
        ("k562", "ag"): _load_k562_ag_oracle,
        ("k562", "ag_s2"): _load_k562_ag_s2_oracle,
        ("k562", "dream_rnn"): _load_k562_dream_oracle,
        ("k562", "legnet"): _load_k562_legnet_oracle,
        ("yeast", "dream_rnn"): _load_yeast_dream_oracle,
        ("yeast", "ag"): _load_yeast_ag_oracle,
    }

    key = (task, oracle_type)
    if key not in loaders:
        raise ValueError(
            f"No oracle available for task={task}, oracle_type={oracle_type}. "
            f"Available: {list(loaders.keys())}"
        )

    try:
        return loaders[key]()
    except Exception as e:
        raise RuntimeError(f"Failed to load {oracle_type} oracle for {task}: {e}") from e


def _load_k562_ag_oracle():
    """Load K562 AlphaGenome 10-fold oracle."""
    from collections.abc import Mapping

    import jax
    import jax.numpy as jnp
    import orbax.checkpoint as ocp
    from alphagenome_ft import create_model_with_heads

    from data.k562_full import MPRA_DOWNSTREAM, MPRA_UPSTREAM
    from models.alphagenome_heads import register_s2f_head

    oracle_dir = REPO / "outputs" / "ag_hashfrag_oracle_cached"
    if not oracle_dir.exists():
        oracle_dir = REPO / "outputs" / "stage2_k562_full_train"

    ckpt_paths = sorted(
        [
            p / "best_model" / "checkpoint"
            for p in sorted(oracle_dir.glob("oracle_*"))
            if (p / "best_model" / "checkpoint").exists()
        ]
    )
    if not ckpt_paths:
        raise FileNotFoundError(f"No AG oracle checkpoints in {oracle_dir}")

    flank_5 = MPRA_UPSTREAM[-200:]
    flank_3 = MPRA_DOWNSTREAM[:200]
    mapping = {"A": 0, "C": 1, "G": 2, "T": 3}

    def _encode_flanks(flank: str) -> np.ndarray:
        enc = np.zeros((200, 4), dtype=np.float32)
        for i, c in enumerate(flank):
            if c in mapping:
                enc[i, mapping[c]] = 1.0
        return enc

    f5_enc = _encode_flanks(flank_5)
    f3_enc = _encode_flanks(flank_3)

    head_name = "alphagenome_k562_head_hashfrag_boda_flatten_512_512_v4"
    register_s2f_head(
        head_name=head_name,
        arch="boda-flatten-512-512",
        task_mode="human",
        num_tracks=1,
        dropout_rate=0.1,
    )
    weights_path = _ag_weights_path()
    model = create_model_with_heads(
        "all_folds",
        heads=[head_name],
        checkpoint_path=weights_path,
        use_encoder_output=True,
        detach_backbone=True,
    )

    @jax.jit
    def predict_step(params, state, sequences):
        return model._predict(
            params,
            state,
            sequences,
            jnp.zeros(len(sequences), dtype=jnp.int32),
            requested_outputs=[head_name],
            negative_strand_mask=jnp.zeros(len(sequences), dtype=bool),
            strand_reindexing=None,
        )[head_name]

    def _merge(base, override):
        if not isinstance(override, Mapping):
            return override
        if not isinstance(base, Mapping):
            return override
        merged = dict(base)
        for k, v in override.items():
            if k in merged and isinstance(merged[k], Mapping) and isinstance(v, Mapping):
                merged[k] = _merge(merged[k], v)
            else:
                merged[k] = v
        return merged

    checkpointer = ocp.StandardCheckpointer()
    params_list = []
    for ckpt_path in ckpt_paths:
        loaded_params, _ = checkpointer.restore(ckpt_path)
        model._params = jax.device_put(_merge(model._params, loaded_params))
        params_list.append(jax.device_put(model._params))
    model_state = model._state

    class _AGOracle(SequenceModel):
        def predict(self, sequences: list[str]) -> np.ndarray:
            n = len(sequences)
            x_fwd = np.stack([self._encode(s) for s in sequences])
            x_rev = x_fwd[:, ::-1, ::-1]
            all_p = []
            for params in params_list:
                pf, pr = [], []
                for i in range(0, n, ORACLE_CHUNK):
                    cf = jnp.array(x_fwd[i : i + ORACLE_CHUNK])
                    cr = jnp.array(x_rev[i : i + ORACLE_CHUNK])
                    pf.append(np.array(predict_step(params, model_state, cf)).reshape(-1))
                    pr.append(np.array(predict_step(params, model_state, cr)).reshape(-1))
                all_p.append((np.concatenate(pf) + np.concatenate(pr)) / 2.0)
            return np.stack(all_p).mean(axis=0).astype(np.float32)

        def _encode(self, seq: str) -> np.ndarray:
            seq = seq.upper()
            if len(seq) < 200:
                pad = 200 - len(seq)
                seq = "N" * (pad // 2) + seq + "N" * (pad - pad // 2)
            elif len(seq) > 200:
                start = (len(seq) - 200) // 2
                seq = seq[start : start + 200]
            core = np.zeros((200, 4), dtype=np.float32)
            for i, c in enumerate(seq):
                if c in mapping:
                    core[i, mapping[c]] = 1.0
            return np.concatenate([f5_enc, core, f3_enc], axis=0)

    logger.info(f"Loaded K562 AG oracle with {len(params_list)} folds")
    return _AGOracle()


def _load_k562_dream_oracle():
    """Load K562 DREAM-RNN oracle ensemble."""
    import torch

    from data.utils import one_hot_encode
    from models.dream_rnn import create_dream_rnn

    oracle_dir = REPO / "outputs" / "oracle_dream_rnn_k562_ensemble"
    runs = []
    for run_dir in sorted(oracle_dir.glob("oracle_*")):
        best = run_dir / "best_model.pt"
        last = run_dir / "last_model.pt"
        if best.exists():
            runs.append(best)
        elif last.exists():
            runs.append(last)

    if not runs:
        raise FileNotFoundError(f"No K562 DREAM-RNN oracle checkpoints in {oracle_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = []
    for ckpt_path in runs:
        try:
            state = torch.load(ckpt_path, map_location="cpu")
        except Exception:
            # Try fallback (last_model.pt if best was corrupted, or vice versa)
            alt = ckpt_path.parent / (
                "last_model.pt" if ckpt_path.name == "best_model.pt" else "best_model.pt"
            )
            if alt.exists():
                try:
                    state = torch.load(alt, map_location="cpu")
                    logger.warning(f"Loaded fallback {alt.name} for {ckpt_path.parent.name}")
                except Exception:
                    logger.warning(f"Skipping corrupt checkpoint: {ckpt_path.parent.name}")
                    continue
            else:
                logger.warning(f"Skipping corrupt checkpoint: {ckpt_path.parent.name}")
                continue
        m = create_dream_rnn(
            input_channels=5,
            sequence_length=200,
            task_mode="k562",
            hidden_dim=320,
            cnn_filters=160,
            dropout_cnn=0.1,
            dropout_lstm=0.1,
        )
        m.load_state_dict(state["model_state_dict"], strict=True)
        m.to(device).eval()
        models.append(m)

    def _encode_k562(seq: str) -> np.ndarray:
        seq = seq.upper()
        if len(seq) < 200:
            pad = 200 - len(seq)
            seq = "N" * (pad // 2) + seq + "N" * (pad - pad // 2)
        elif len(seq) > 200:
            start = (len(seq) - 200) // 2
            seq = seq[start : start + 200]
        oh = one_hot_encode(seq, add_singleton_channel=False)
        rc = np.zeros((1, oh.shape[1]), dtype=np.float32)
        return np.concatenate([oh, rc], axis=0)

    class _DREAMOracleK562(SequenceModel):
        def predict(self, sequences: list[str], batch_size: int = 512) -> np.ndarray:
            encoded = np.stack([_encode_k562(s) for s in sequences])
            all_preds = []
            for m in models:
                fold_preds = []
                for i in range(0, len(encoded), batch_size):
                    batch = torch.from_numpy(encoded[i : i + batch_size]).float().to(device)
                    with torch.no_grad():
                        p = m.predict(batch, use_reverse_complement=True)
                        fold_preds.append(p.cpu().numpy().reshape(-1))
                all_preds.append(np.concatenate(fold_preds))
            return np.stack(all_preds).mean(axis=0).astype(np.float32)

    logger.info(f"Loaded K562 DREAM-RNN oracle with {len(models)} folds")
    return _DREAMOracleK562()


def _load_yeast_dream_oracle():
    """Load the yeast DREAM-RNN k-fold oracle, newest validated ensemble first.

    WHY THE SEARCH ORDER. `oracle_dream_rnn_yeast_kfold_v2` holds the 6-fold ensemble
    trained before the Nov 20 audit, every fold of which stopped at epoch 6 of 6 with
    the reverse-complement channel wired to zero. `yeast_prod` holds the ye43 rebuild:
    10 folds, 12 epochs, best_epoch now 10-11 rather than pinned at the last epoch, and
    scored on the actual DREAM 2022 test set (71,103 held-out sequences, zero overlap
    with train) at Pearson r = 0.9647 / r^2 = 0.9307 / Spearman 0.9673 as an ensemble
    against 0.9595 for a single fold. Every yeast pool labelled from here on should be
    labelled by that one, so it is tried first and the old directory is kept only as a
    fallback for reproducing pre-Nov-23 pools.
    """
    import torch

    from models.dream_rnn import create_dream_rnn

    candidates = [
        (REPO / "outputs" / "yeast_prod", "fold_*_e12_prod"),
        (REPO / "outputs" / "oracle_dream_rnn_yeast_kfold_v2", "oracle_*"),
    ]
    runs = []
    for oracle_dir, pattern in candidates:
        runs = [p / "best_model.pt" for p in sorted(oracle_dir.glob(pattern))]
        runs = [p for p in runs if p.exists()]
        if runs:
            break

    if not runs:
        raise FileNotFoundError(
            "No yeast DREAM oracle checkpoints in " + " or ".join(str(d / p) for d, p in candidates)
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = []
    for ckpt_path in runs:
        state = torch.load(ckpt_path, map_location="cpu")
        # Width from the checkpoint's own stamped args, not from constants here. The
        # two oracle generations were trained by different scripts and a mismatch would
        # surface as an opaque strict-load failure rather than as "wrong width".
        ck = state.get("args") or {}
        m = create_dream_rnn(
            input_channels=6,
            sequence_length=150,
            task_mode="yeast",
            cnn_filters=ck.get("cnn_filters", 256),
            hidden_dim=ck.get("hidden_dim", 320),
            **{k: ck[k] for k in ("dropout_cnn", "dropout_lstm") if k in ck and ck[k] is not None},
        )
        # The two oracle generations also disagree on where the weights live: the ye43
        # production rebuild writes "state_dict", the older v2 folds "model_state_dict".
        # Pick whichever is present rather than assuming, so a checkpoint with neither
        # names itself instead of raising a bare KeyError from inside the loader -- which
        # is how this surfaced on Nov 24, as five failed yeast pool builds all reporting
        # "Failed to load dream_rnn oracle for yeast: 'model_state_dict'".
        sd = next((state[k] for k in ("state_dict", "model_state_dict") if k in state), None)
        if sd is None:
            raise KeyError(
                f"{ckpt_path} holds no recognisable weights: expected 'state_dict' or "
                f"'model_state_dict', found {sorted(state)}"
            )
        m.load_state_dict(sd, strict=True)
        m.to(device).eval()
        models.append(m)

    from data.utils import one_hot_encode

    class _DREAMOracle(SequenceModel):
        def predict(self, sequences: list[str], batch_size: int = 512) -> np.ndarray:
            encoded = []
            for seq in sequences:
                base = one_hot_encode(seq, add_singleton_channel=False)
                rc = np.zeros((1, len(seq)), dtype=np.float32)
                singleton = np.zeros((1, len(seq)), dtype=np.float32)
                encoded.append(np.concatenate([base, rc, singleton], axis=0))
            encoded = np.stack(encoded)

            all_preds = []
            for m in models:
                fold_preds = []
                for i in range(0, len(encoded), batch_size):
                    batch = torch.from_numpy(encoded[i : i + batch_size]).float().to(device)
                    with torch.no_grad():
                        p = m.predict(batch, use_reverse_complement=True)
                        fold_preds.append(p.cpu().numpy().reshape(-1))
                all_preds.append(np.concatenate(fold_preds))
            return np.stack(all_preds).mean(axis=0).astype(np.float32)

    logger.info(f"Loaded yeast DREAM oracle with {len(models)} folds")
    return _DREAMOracle()


def _load_yeast_ag_oracle():
    """Load yeast AlphaGenome oracle (S1 head-only, cached)."""
    import jax
    import jax.numpy as jnp
    from alphagenome_ft import create_model_with_heads

    from models.alphagenome_heads import register_s2f_head
    from models.embedding_cache import (
        build_encoder_fn,
        build_head_only_predict_fn,
        reinit_head_params,
    )

    oracle_dir = REPO / "outputs" / "oracle_alphagenome_yeast_ensemble"
    ckpt_dirs = sorted([d for d in oracle_dir.glob("oracle_*") if (d / "best_model").exists()])
    if not ckpt_dirs:
        raise FileNotFoundError(f"No yeast AG oracle checkpoints in {oracle_dir}")

    head_name = "ag_yeast_boda_flatten_512_512_v4"
    register_s2f_head(
        head_name=head_name,
        arch="boda-flatten-512-512",
        task_mode="yeast",
        num_tracks=18,
        dropout_rate=0.1,
    )
    weights_path = _ag_weights_path()
    model = create_model_with_heads(
        "all_folds",
        heads=[head_name],
        checkpoint_path=weights_path,
        use_encoder_output=True,
        detach_backbone=True,
    )
    reinit_head_params(model, head_name, num_tokens=3, dim=1536)

    encoder_fn = build_encoder_fn(model)
    head_predict_fn = build_head_only_predict_fn(model, head_name)

    # Load each oracle fold's head params
    from collections.abc import Mapping

    import orbax.checkpoint as ocp

    def _merge(base, override):
        if not isinstance(override, Mapping) or not isinstance(base, Mapping):
            return override
        merged = dict(base)
        for k, v in override.items():
            if k in merged and isinstance(merged[k], Mapping) and isinstance(v, Mapping):
                merged[k] = _merge(merged[k], v)
            else:
                merged[k] = v
        return merged

    checkpointer = ocp.StandardCheckpointer()
    params_list = []
    for ckpt_dir in ckpt_dirs:
        loaded_params, _ = checkpointer.restore(ckpt_dir / "best_model" / "checkpoint")
        model._params = jax.device_put(_merge(model._params, loaded_params))
        params_list.append(jax.device_put(model._params))

    mapping = {"A": 0, "C": 1, "G": 2, "T": 3}

    def _encode_yeast(seq: str) -> np.ndarray:
        from data.yeast import build_yeast_context

        full = build_yeast_context(seq, window=YEAST_WINDOW)
        out = np.zeros((YEAST_WINDOW, 4), dtype=np.float32)
        start = 0
        for i, c in enumerate(full):
            if i + start < 384 and c in mapping:
                out[i + start, mapping[c]] = 1.0
        return out

    class _AGOracleYeast(SequenceModel):
        def predict(self, sequences: list[str]) -> np.ndarray:
            all_preds = []
            for params in params_list:
                preds = []
                for i in range(0, len(sequences), 128):
                    batch = sequences[i : i + 128]
                    x = np.stack([_encode_yeast(s) for s in batch])
                    emb = encoder_fn(jnp.array(x), jnp.zeros(len(batch), dtype=jnp.int32))
                    emb_f32 = jnp.array(emb, dtype=jnp.float32)
                    org = jnp.zeros(len(batch), dtype=jnp.int32)
                    p = head_predict_fn(params, emb_f32, org)
                    # For yeast 18-bin: convert logits to expected expression
                    p_np = np.array(p)
                    if p_np.ndim == 2 and p_np.shape[1] == 18:
                        # Softmax → expected bin index
                        from scipy.special import softmax

                        probs = softmax(p_np, axis=1)
                        bins = np.arange(18)
                        p_np = (probs * bins).sum(axis=1)
                    preds.append(p_np.reshape(-1))
                all_preds.append(np.concatenate(preds))
            return np.stack(all_preds).mean(axis=0).astype(np.float32)

    logger.info(f"Loaded yeast AG oracle with {len(params_list)} folds")
    return _AGOracleYeast()


def _load_k562_legnet_oracle():
    """Load K562 LegNet 10-fold oracle ensemble."""
    import torch

    from data.utils import one_hot_encode
    from models.legnet import LegNet

    oracle_dir = REPO / "outputs" / "oracle_legnet_k562_ensemble"
    runs = []
    for run_dir in sorted(oracle_dir.glob("oracle_*")):
        best = run_dir / "best_model.pt"
        last = run_dir / "last_model.pt"
        if best.exists():
            runs.append(best)
        elif last.exists():
            runs.append(last)

    if not runs:
        raise FileNotFoundError(f"No K562 LegNet oracle checkpoints in {oracle_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = []
    for ckpt_path in runs:
        try:
            state = torch.load(ckpt_path, map_location="cpu")
        except Exception:
            alt = ckpt_path.parent / (
                "last_model.pt" if ckpt_path.name == "best_model.pt" else "best_model.pt"
            )
            if alt.exists():
                try:
                    state = torch.load(alt, map_location="cpu")
                except Exception:
                    logger.warning(f"Skipping corrupt checkpoint: {ckpt_path.parent.name}")
                    continue
            else:
                logger.warning(f"Skipping corrupt checkpoint: {ckpt_path.parent.name}")
                continue
        m = LegNet(in_channels=4, task_mode="k562")
        m.load_state_dict(state["model_state_dict"], strict=True)
        m.to(device).eval()
        models.append(m)

    def _encode_k562(seq: str) -> np.ndarray:
        seq = seq.upper()
        if len(seq) < 200:
            pad = 200 - len(seq)
            seq = "N" * (pad // 2) + seq + "N" * (pad - pad // 2)
        elif len(seq) > 200:
            start = (len(seq) - 200) // 2
            seq = seq[start : start + 200]
        return one_hot_encode(seq, add_singleton_channel=False)

    class _LegNetOracleK562(SequenceModel):
        def predict(self, sequences: list[str], batch_size: int = 512) -> np.ndarray:
            encoded = np.stack([_encode_k562(s) for s in sequences])
            all_preds = []
            for m in models:
                fold_preds = []
                for i in range(0, len(encoded), batch_size):
                    batch = torch.from_numpy(encoded[i : i + batch_size]).float().to(device)
                    with torch.no_grad():
                        p = m(batch).cpu().numpy().reshape(-1)
                        fold_preds.append(p)
                all_preds.append(np.concatenate(fold_preds))
            return np.stack(all_preds).mean(axis=0).astype(np.float32)

    logger.info(f"Loaded K562 LegNet oracle with {len(models)} folds")
    return _LegNetOracleK562()


def _load_k562_ag_s2_oracle():
    """Load K562 AlphaGenome S2 (fine-tuned) 10-fold oracle with live inference.

    Loads the full S2 checkpoints (fine-tuned encoder + head) and runs live
    inference, averaging predictions across folds with RC averaging.

    Also loads pre-computed pseudo-labels as a fast lookup cache: sequences
    found in the cache are returned immediately, novel sequences (e.g. from
    EvoAug, mutagenesis, dinuc_shuffle) fall back to live model inference.
    """
    import os

    import jax
    import jax.numpy as jnp
    import orbax.checkpoint as ocp
    from alphagenome_ft import create_model_with_heads

    from data.k562_full import MPRA_DOWNSTREAM, MPRA_UPSTREAM
    from models.alphagenome_heads import register_s2f_head

    # ── Locate S2 oracle checkpoints ─────────────────────────────────────
    # Explicit override: AG_S2_ORACLE_DIR points directly at a dir containing
    # fold_*/best_model/checkpoint (e.g. the bias comparison scores the same
    # battery under oracle_full856k_clean/s2 and oracle_no_designed/s2).
    _override = os.environ.get("AG_S2_ORACLE_DIR", "").strip()
    if _override:
        oracle_dir = Path(_override)
        logger.info("AG_S2 oracle dir overridden via AG_S2_ORACLE_DIR=%s", oracle_dir)
    else:
        # Canonical AG_S2 oracle = oracle_v3 (chromosome 10-fold: genomic+SNV split
        # by chromosome, designed split randomly; 8-train/1-val/1-test rotation).
        #
        # Superseded full856k_clean, which used a RANDOM 10-fold split and took its
        # Stage-1 init from a different fold scheme -- 90.0% of every S2 test fold sat
        # in the matching S1 fold's training set. oracle_v3 measures 0.00% leakage,
        # TEST pearson 0.9311 (sd 0.0051), and uses --pad-mode context.
        #
        # This default matters for provenance: label_pool.py only STAMPS its
        # --oracle-id into the output, it does not use it to choose a checkpoint. If
        # this default is stale, a pool can be labelled by one oracle and stamped as
        # another, which is exactly the audit this project has already had to do once.
        oracle_dir = REPO / "outputs" / "oracle_v3" / "s2"
        n_folds = (
            len(
                [p for p in oracle_dir.glob("fold_*") if (p / "best_model" / "checkpoint").exists()]
            )
            if oracle_dir.exists()
            else 0
        )
        if n_folds < 10:
            raise FileNotFoundError(
                f"Canonical AG_S2 oracle {oracle_dir} has {n_folds}/10 folds. "
                "Refusing to fall back to a legacy oracle — set AG_S2_ORACLE_DIR "
                "explicitly to use a different ensemble."
            )
    ckpt_paths = sorted(
        [
            p / "best_model" / "checkpoint"
            for p in sorted(oracle_dir.glob("fold_*"))
            if (p / "best_model" / "checkpoint").exists()
        ]
    )
    if not ckpt_paths:
        raise FileNotFoundError(
            f"No AG S2 oracle checkpoints in {oracle_dir}.\n"
            f"Either point ALBENCH_ORACLE_DIR at an existing ensemble, or train one:\n"
            f"  python experiments/train_oracle_s2_v2.py --fold-id 0   (repeat 0..9)\n"
            f"A single fold is enough to develop against; all ten are only needed to "
            f"reproduce the reported label quality. See `albench doctor`."
        )

    # ── Flanking sequence encoding (same as S1 oracle) ───────────────────
    flank_5 = MPRA_UPSTREAM[-200:]
    flank_3 = MPRA_DOWNSTREAM[:200]
    mapping = {"A": 0, "C": 1, "G": 2, "T": 3}

    def _encode_flanks(flank: str) -> np.ndarray:
        enc = np.zeros((200, 4), dtype=np.float32)
        for i, c in enumerate(flank):
            if c in mapping:
                enc[i, mapping[c]] = 1.0
        return enc

    f5_enc = _encode_flanks(flank_5)
    f3_enc = _encode_flanks(flank_3)

    # ── Load all fold checkpoints ────────────────────────────────────────
    # S2 checkpoints contain the FULL model (encoder + head), so we load
    # them directly (no _merge needed, unlike S1 head-only checkpoints).
    checkpointer = ocp.StandardCheckpointer()
    params_list = []
    for ckpt_path in ckpt_paths:
        loaded_params, _ = checkpointer.restore(ckpt_path)
        params_list.append(jax.device_put(loaded_params))

    # ── Build model with the S2 oracle head ──────────────────────────────
    # Detect the head module name from the checkpoint itself: the apply tree
    # haiku builds is keyed by head_name, so it MUST equal the name the
    # checkpoint was trained under. Hardcoding a stale name (e.g. the old
    # hashfrag head) makes haiku look up params that don't exist and crash
    # with "Unable to retrieve parameter 'scale' for module '.../~predict/norm'".
    # Haiku params are a flat dict keyed by module path, e.g.
    # "head/<head_name>/~predict/norm" -> {"scale": ..., "offset": ...}.
    head_names = sorted(
        {k.split("/")[1] for k in params_list[0] if k.startswith("head/") and "/" in k[5:]}
    )
    if len(head_names) != 1:
        raise ValueError(
            f"Expected exactly one head in AG_S2 oracle checkpoint {ckpt_paths[0]}, "
            f"found {len(head_names)}: {head_names}"
        )
    head_name = head_names[0]
    logger.info("AG_S2 oracle head detected from checkpoint: %s", head_name)
    register_s2f_head(
        head_name=head_name,
        arch="boda-flatten-512-512",
        task_mode="human",
        num_tracks=1,
        dropout_rate=0.1,
    )
    weights_path = _ag_weights_path()
    model = create_model_with_heads(
        "all_folds",
        heads=[head_name],
        checkpoint_path=weights_path,
        use_encoder_output=True,
        detach_backbone=False,  # S2: use fine-tuned encoder, no gradient detach
    )

    @jax.jit
    def predict_step(params, state, sequences):
        return model._predict(
            params,
            state,
            sequences,
            jnp.zeros(len(sequences), dtype=jnp.int32),
            requested_outputs=[head_name],
            negative_strand_mask=jnp.zeros(len(sequences), dtype=bool),
            strand_reindexing=None,
        )[head_name]

    model_state = model._state

    # ── Build pseudo-label lookup cache (optional, for speed) ────────────
    seq_to_label: dict[str, float] = {}
    pseudolabel_dir = REPO / "outputs" / "oracle_pseudolabels_stage2_k562_ag"
    if (pseudolabel_dir / "summary.json").exists():
        from data.k562 import K562Dataset

        logger.info(f"  Loading pseudo-label cache from {pseudolabel_dir}")
        ds_train = K562Dataset(data_path=str(REPO / "data" / "k562"), split="train")
        train_npz = np.load(pseudolabel_dir / "train_oracle_labels.npz")
        oof_labels = train_npz["oof_oracle"]
        for i, seq in enumerate(ds_train.sequences):
            seq_to_label[str(seq).upper()] = float(oof_labels[i])

        for npz_name in [
            "val_oracle_labels.npz",
            "test_in_dist_oracle_labels.npz",
            "test_ood_oracle_labels.npz",
        ]:
            npz_path = pseudolabel_dir / npz_name
            if npz_path.exists():
                split_name = npz_name.replace("_oracle_labels.npz", "")
                ds_split = None
                if split_name == "val":
                    ds_split = K562Dataset(data_path=str(REPO / "data" / "k562"), split="val")
                if ds_split is not None:
                    split_npz = np.load(npz_path)
                    split_labels = split_npz["oracle_mean"]
                    for i, seq in enumerate(ds_split.sequences):
                        seq_to_label[str(seq).upper()] = float(split_labels[i])
        logger.info(f"  Pseudo-label cache: {len(seq_to_label):,} sequences")
    else:
        logger.info("  No pseudo-label cache found; all inference will be live")

    # ── Oracle wrapper with cache + live inference fallback ───────────────
    class _AGS2Oracle(SequenceModel):
        def predict(self, sequences: list[str]) -> np.ndarray:
            # Split into cached vs novel sequences
            cached_idx = []
            novel_idx = []
            for i, seq in enumerate(sequences):
                key = str(seq).upper()
                if key in seq_to_label:
                    cached_idx.append(i)
                else:
                    novel_idx.append(i)

            results = np.zeros(len(sequences), dtype=np.float32)

            # Fill cached results
            for i in cached_idx:
                results[i] = seq_to_label[str(sequences[i]).upper()]

            # Live inference for novel sequences
            if novel_idx:
                novel_seqs = [sequences[i] for i in novel_idx]
                novel_preds = self._live_predict(novel_seqs)
                for j, i in enumerate(novel_idx):
                    results[i] = novel_preds[j]

            if cached_idx and novel_idx:
                logger.info(
                    f"  AG S2 oracle: {len(cached_idx)} cached, {len(novel_idx)} live inference"
                )
            return results

        def _live_predict(self, sequences: list[str]) -> np.ndarray:
            """Run live S2 inference with RC averaging across all folds."""
            n = len(sequences)
            x_fwd = np.stack([self._encode(s) for s in sequences])
            x_rev = x_fwd[:, ::-1, ::-1]
            all_p = []
            for params in params_list:
                pf, pr = [], []
                for i in range(0, n, ORACLE_CHUNK):
                    cf = jnp.array(x_fwd[i : i + ORACLE_CHUNK])
                    cr = jnp.array(x_rev[i : i + ORACLE_CHUNK])
                    pf.append(np.array(predict_step(params, model_state, cf)).reshape(-1))
                    pr.append(np.array(predict_step(params, model_state, cr)).reshape(-1))
                all_p.append((np.concatenate(pf) + np.concatenate(pr)) / 2.0)
            return np.stack(all_p).mean(axis=0).astype(np.float32)

        def _encode(self, seq: str) -> np.ndarray:
            seq = seq.upper()
            if len(seq) < 200:
                pad = 200 - len(seq)
                seq = "N" * (pad // 2) + seq + "N" * (pad - pad // 2)
            elif len(seq) > 200:
                start = (len(seq) - 200) // 2
                seq = seq[start : start + 200]
            core = np.zeros((200, 4), dtype=np.float32)
            for i, c in enumerate(seq):
                if c in mapping:
                    core[i, mapping[c]] = 1.0
            return np.concatenate([f5_enc, core, f3_enc], axis=0)

    logger.info(f"Loaded K562 AG S2 oracle with {len(params_list)} folds (live inference)")
    return _AGS2Oracle()


# ---------------------------------------------------------------------------
# AG S1 student (head-only, on-the-fly encoding)
# ---------------------------------------------------------------------------

# Lazy-loaded AG model + encoder (shared across all training runs)
_AG_MODEL_CACHE: dict[str, Any] = {}


def _get_ag_model_and_encoder(task: str):
    """Load AG model and build encoder/head functions once, cache for reuse."""
    if task in _AG_MODEL_CACHE:
        return _AG_MODEL_CACHE[task]

    import jax
    import jax.numpy as jnp
    import optax
    from alphagenome_ft import create_model_with_heads

    from models.alphagenome_heads import register_s2f_head
    from models.embedding_cache import (
        build_encoder_fn,
        build_head_only_predict_fn,
        build_head_only_train_fn,
        reinit_head_params,
    )

    if task == "k562":
        head_name = "exp1_s1_k562"
        num_tokens, num_tracks = 5, 1
        task_mode = "human"
    else:
        head_name = "exp1_s1_yeast"
        num_tokens, num_tracks = 3, 1  # 1 track: predicting single scalar expression
        task_mode = "yeast"

    register_s2f_head(
        head_name=head_name,
        arch="boda-flatten-512-512",
        task_mode=task_mode,
        num_tracks=num_tracks,
        dropout_rate=0.1,
    )
    weights_path = _ag_weights_path()
    model = create_model_with_heads(
        "all_folds",
        heads=[head_name],
        checkpoint_path=weights_path,
        use_encoder_output=True,
        detach_backbone=True,
    )
    reinit_head_params(model, head_name, num_tokens=num_tokens, dim=1536)

    encoder_fn = build_encoder_fn(model)
    head_predict_fn = build_head_only_predict_fn(model, head_name)
    head_train_fn = build_head_only_train_fn(model, head_name)

    result = {
        "model": model,
        "head_name": head_name,
        "encoder_fn": encoder_fn,
        "head_predict_fn": head_predict_fn,
        "head_train_fn": head_train_fn,
        "num_tokens": num_tokens,
        "num_tracks": num_tracks,
    }
    _AG_MODEL_CACHE[task] = result
    logger.info(f"AG S1 model loaded for {task} (T={num_tokens}, tracks={num_tracks})")
    return result


_AG_MULTITASK_CACHE: dict[str, Any] = {}


def _get_ag_model_and_encoder_multitask(task: str):
    """Load AG model with a 3-output multitask head (K562, HepG2, SknSh).

    Similar to ``_get_ag_model_and_encoder`` but registers a head with
    ``num_tracks=3`` for simultaneous prediction of all three cell types.
    """
    cache_key = f"{task}_multitask"
    if cache_key in _AG_MULTITASK_CACHE:
        return _AG_MULTITASK_CACHE[cache_key]

    from alphagenome_ft import create_model_with_heads

    from models.alphagenome_heads import register_s2f_head
    from models.embedding_cache import (
        build_encoder_fn,
        build_head_only_predict_fn,
        build_head_only_train_fn,
        reinit_head_params,
    )

    head_name = "exp1_s1_k562_multitask"
    num_tokens, num_tracks = 5, 3
    task_mode = "human"

    register_s2f_head(
        head_name=head_name,
        arch="boda-flatten-512-512",
        task_mode=task_mode,
        num_tracks=num_tracks,
        dropout_rate=0.1,
    )
    weights_path = _ag_weights_path()
    model = create_model_with_heads(
        "all_folds",
        heads=[head_name],
        checkpoint_path=weights_path,
        use_encoder_output=True,
        detach_backbone=True,
    )
    reinit_head_params(model, head_name, num_tokens=num_tokens, dim=1536)

    encoder_fn = build_encoder_fn(model)
    head_predict_fn = build_head_only_predict_fn(model, head_name)
    head_train_fn = build_head_only_train_fn(model, head_name)

    result = {
        "model": model,
        "head_name": head_name,
        "encoder_fn": encoder_fn,
        "head_predict_fn": head_predict_fn,
        "head_train_fn": head_train_fn,
        "num_tokens": num_tokens,
        "num_tracks": num_tracks,
    }
    _AG_MULTITASK_CACHE[cache_key] = result
    logger.info(f"AG S1 multitask model loaded for {task} (T={num_tokens}, tracks={num_tracks})")
    return result


def _encode_sequences_for_ag(
    sequences: list[str], task: str, encoder_fn, batch_size: int = 128
) -> np.ndarray:
    """Encode sequences with frozen AG encoder. Returns (N, T, D) float16 array."""
    import jax.numpy as jnp

    mapping = {"A": 0, "C": 1, "G": 2, "T": 3}

    if task == "k562":
        from data.k562_full import MPRA_DOWNSTREAM, MPRA_UPSTREAM

        flank_5 = MPRA_UPSTREAM[-200:]
        flank_3 = MPRA_DOWNSTREAM[:200]

        def _encode_one(seq: str) -> np.ndarray:
            seq = seq.upper()
            if len(seq) < 200:
                pad = 200 - len(seq)
                seq = "N" * (pad // 2) + seq + "N" * (pad - pad // 2)
            elif len(seq) > 200:
                start = (len(seq) - 200) // 2
                seq = seq[start : start + 200]
            full = flank_5 + seq + flank_3
            out = np.zeros((600, 4), dtype=np.float32)
            for i, c in enumerate(full):
                if c in mapping:
                    out[i, mapping[c]] = 1.0
            return out

    else:  # yeast
        # Yeast plasmid flanks for AlphaGenome (54bp 5' + 89bp 3')

        from data.yeast import build_yeast_context

        def _encode_one(seq: str) -> np.ndarray:
            full_str = build_yeast_context(seq, window=YEAST_WINDOW)
            out = np.zeros((YEAST_WINDOW, 4), dtype=np.float32)
            for i, c in enumerate(full_str):
                if c in mapping:
                    out[i, mapping[c]] = 1.0
            return out

    # Encode all sequences in batches
    all_embs = []
    for i in range(0, len(sequences), batch_size):
        batch = sequences[i : i + batch_size]
        x = np.stack([_encode_one(s) for s in batch])
        emb = np.array(encoder_fn(jnp.array(x), jnp.zeros(len(batch), dtype=jnp.int32)))
        all_embs.append(emb.astype(np.float16))
    return np.concatenate(all_embs, axis=0)


def _train_ag_s1_student(
    task: str,
    sequences: list[str],
    labels: np.ndarray,
    lr: float,
    batch_size: int,
    seed: int,
    pre_encoded_embs: np.ndarray | None = None,
    multitask_labels: dict[str, np.ndarray] | None = None,
    epochs: int = 50,
    patience: int = 5,
) -> SequenceModel:
    """Train an AG S1 student (frozen encoder, head-only).

    Args:
        pre_encoded_embs: If provided, skip encoding and use these embeddings
            directly. Shape ``(N, T, 1536)`` in float16. This avoids re-encoding
            the same sequences for each HP config / replicate.
        multitask_labels: If provided, train a 3-output head predicting all
            cell types simultaneously.  Dict mapping cell line name to label
            array, e.g. ``{"k562": arr0, "hepg2": arr1, "sknsh": arr2}``.
            Labels may contain NaN for missing values (masked in loss).
            When set, ``labels`` is ignored and the returned student exposes a
            ``cell_type_idx`` attribute to select the output column for
            ``predict()`` (default 0 = K562).
    """
    import jax
    import jax.numpy as jnp
    import optax

    is_multitask = multitask_labels is not None

    if is_multitask:
        ag = _get_ag_model_and_encoder_multitask(task)
    else:
        ag = _get_ag_model_and_encoder(task)
    model = ag["model"]
    head_train_fn = ag["head_train_fn"]
    head_predict_fn = ag["head_predict_fn"]
    encoder_fn = ag["encoder_fn"]

    from models.embedding_cache import reinit_head_params

    # Re-init head for each training run (fresh weights)
    reinit_head_params(model, ag["head_name"], num_tokens=ag["num_tokens"], dim=1536, rng=seed)

    # Use pre-encoded embeddings if available, otherwise encode now
    if pre_encoded_embs is not None:
        train_embs = pre_encoded_embs
        logger.info(f"  Using pre-encoded embeddings: {train_embs.shape}")
    else:
        logger.info(f"  Encoding {len(sequences):,} sequences with AG encoder...")
        train_embs = _encode_sequences_for_ag(sequences, task, encoder_fn)
        logger.info(f"  Embeddings shape: {train_embs.shape}")

    # Build target array: (N,) for single-task, (N, 3) for multitask
    if is_multitask:
        # Stack cell-type labels into (N, 3) array; order: k562, hepg2, sknsh
        _mt_order = ["k562", "hepg2", "sknsh"]
        mt_arrays = []
        for cl in _mt_order:
            if cl in multitask_labels:
                cl_labels = multitask_labels[cl].astype(np.float32)
                # If training sequences were oversampled (N > pool), re-index
                if len(sequences) > len(cl_labels):
                    # The main `labels` was built by the oracle from sampled sequences.
                    # Map back to pool indices: sequences[i] → pool index → cl_labels[pool_idx]
                    # For ground_truth oracle, labels == pool_labels[sampled_indices].
                    # Use modulo indexing as sequences are sampled with replacement from pool.
                    indices = np.arange(len(sequences)) % len(cl_labels)
                    cl_labels = cl_labels[indices]
                mt_arrays.append(cl_labels)
            else:
                # Missing cell line -> all NaN (will be masked in loss)
                mt_arrays.append(np.full(len(sequences), np.nan, dtype=np.float32))
        all_targets = np.stack(mt_arrays, axis=1)  # (N, 3)
        # Pre-compute NaN mask (True = valid)
        valid_mask_np = ~np.isnan(all_targets)
        logger.info(
            f"  Multitask targets shape: {all_targets.shape}, "
            f"valid per track: {valid_mask_np.sum(axis=0).tolist()}"
        )
    else:
        all_targets = labels

    # Setup optimizer
    optimizer = optax.adamw(learning_rate=lr, weight_decay=1e-6)
    opt_state = optimizer.init(model._params)
    jax_rng = jax.random.PRNGKey(seed)

    if is_multitask:

        @jax.jit
        def train_step(params, current_opt_state, step_rng, emb, targets, org_idx):
            def loss_func(p):
                preds = head_train_fn(p, step_rng, emb, org_idx)  # (B, 3)
                # Mask NaN targets: replace NaN with 0 in both pred and target
                valid = jnp.isfinite(targets)  # (B, 3)
                safe_targets = jnp.where(valid, targets, 0.0)
                safe_preds = jnp.where(valid, preds, 0.0)
                sq_err = (safe_preds - safe_targets) ** 2
                # Mean over valid entries only
                return jnp.sum(sq_err) / jnp.maximum(jnp.sum(valid), 1.0)

            loss, grads = jax.value_and_grad(loss_func)(params)
            updates, next_opt_state = optimizer.update(grads, current_opt_state, params)
            return optax.apply_updates(params, updates), next_opt_state, loss

        @jax.jit
        def eval_step(params, emb, org_idx):
            preds = head_predict_fn(params, emb, org_idx)  # (B, 3)
            return preds

    else:

        @jax.jit
        def train_step(params, current_opt_state, step_rng, emb, targets, org_idx):
            def loss_func(p):
                preds = head_train_fn(p, step_rng, emb, org_idx)
                pred = jnp.squeeze(preds, axis=-1) if preds.ndim > 1 else preds
                return jnp.mean((pred - targets) ** 2)

            loss, grads = jax.value_and_grad(loss_func)(params)
            updates, next_opt_state = optimizer.update(grads, current_opt_state, params)
            return optax.apply_updates(params, updates), next_opt_state, loss

        @jax.jit
        def eval_step(params, emb, org_idx):
            preds = head_predict_fn(params, emb, org_idx)
            return jnp.squeeze(preds, axis=-1) if preds.ndim > 1 else preds

    # Training loop
    n_train = len(sequences)
    rng_perm = np.random.default_rng(seed)
    best_loss = float("inf")
    patience_counter = 0
    best_params = None

    for epoch in range(epochs):
        perm = rng_perm.permutation(n_train)
        epoch_losses = []
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            emb = jnp.array(train_embs[idx].astype(np.float32))
            targets = jnp.array(all_targets[idx])
            org_idx = jnp.zeros(len(idx), dtype=jnp.int32)
            jax_rng, step_rng = jax.random.split(jax_rng)
            model._params, opt_state, loss = train_step(
                model._params, opt_state, step_rng, emb, targets, org_idx
            )
            epoch_losses.append(float(loss))

        # The MEAN over the epoch, not the last batch. A single batch's loss swings far more
        # than the epoch-to-epoch improvement being tested, so stopping on it fires on noise;
        # that is why S1 kept halting around epoch 6 of a nominal 50.
        epoch_loss = float(np.mean(epoch_losses)) if epoch_losses else float("inf")
        if epoch_loss < best_loss - 1e-5:
            best_loss = epoch_loss
            patience_counter = 0
            # Keep the weights that earned the best loss. Without this, stopping handed back
            # whatever params happened to exist when patience ran out -- which is strictly
            # worse than the epoch it claimed to select.
            best_params = jax.device_get(model._params)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.info(f"  AG S1 early stop at epoch {epoch + 1} (best {best_loss:.5f})")
                break
    if best_params is not None:
        model._params = jax.device_put(best_params)

    # Return a SequenceModel wrapper
    frozen_params = jax.device_get(model._params)

    if is_multitask:

        class _AGS1MultitaskStudent(SequenceModel):
            _frozen_params = frozen_params  # expose for checkpoint saving
            cell_type_idx: int = 0  # default: K562 (0=k562, 1=hepg2, 2=sknsh)

            def predict(self, seqs: list[str]) -> np.ndarray:
                embs = _encode_sequences_for_ag(seqs, task, encoder_fn)
                preds = []
                for i in range(0, len(seqs), 256):
                    emb = jnp.array(embs[i : i + 256].astype(np.float32))
                    org = jnp.zeros(emb.shape[0], dtype=jnp.int32)
                    p = eval_step(frozen_params, emb, org)  # (B, 3)
                    preds.append(np.array(p)[:, self.cell_type_idx])
                return np.concatenate(preds)

            def predict_all(self, seqs: list[str]) -> np.ndarray:
                """Predict all 3 cell types. Returns (N, 3) array."""
                embs = _encode_sequences_for_ag(seqs, task, encoder_fn)
                preds = []
                for i in range(0, len(seqs), 256):
                    emb = jnp.array(embs[i : i + 256].astype(np.float32))
                    org = jnp.zeros(emb.shape[0], dtype=jnp.int32)
                    p = eval_step(frozen_params, emb, org)  # (B, 3)
                    preds.append(np.array(p))
                return np.concatenate(preds, axis=0)

        return _AGS1MultitaskStudent()

    else:

        class _AGS1Student(SequenceModel):
            _frozen_params = frozen_params  # expose for checkpoint saving

            def predict(self, seqs: list[str]) -> np.ndarray:
                embs = _encode_sequences_for_ag(seqs, task, encoder_fn)
                preds = []
                for i in range(0, len(seqs), 256):
                    emb = jnp.array(embs[i : i + 256].astype(np.float32))
                    org = jnp.zeros(emb.shape[0], dtype=jnp.int32)
                    p = eval_step(frozen_params, emb, org)
                    preds.append(np.array(p).reshape(-1))
                return np.concatenate(preds)

        return _AGS1Student()


def _train_ag_s2_student(
    task: str,
    sequences: list[str],
    labels: np.ndarray,
    encoder_lr: float,
    batch_size: int,
    seed: int,
    s1_checkpoint: str | None = None,
) -> SequenceModel:
    """Train an AG S2 student (joint encoder + head fine-tuning).

    Uses differential learning rates: encoder_lr for unfrozen encoder blocks,
    head_lr (from S2_CONFIG) for the head, and zero for frozen layers.

    If s1_checkpoint is provided, loads S1 head weights for warm start.
    Otherwise starts from random head initialization (cold start).
    """
    import jax
    import jax.numpy as jnp
    import optax
    from alphagenome_ft import create_model_with_heads

    from models.alphagenome_heads import register_s2f_head
    from models.embedding_cache import reinit_head_params

    s2_cfg = S2_CONFIG[task]
    head_lr = s2_cfg["head_lr"]
    wd = s2_cfg["weight_decay"]
    unfreeze_blocks = s2_cfg["unfreeze_blocks"]
    # Allow override via environment variable (for HP sweep scripts)
    uf_env = os.environ.get("S2_UNFREEZE_BLOCKS")
    if uf_env:
        unfreeze_blocks = [int(b) for b in uf_env.split(",")]
        logger.info(
            f"  S2: unfreeze_blocks overridden to {unfreeze_blocks} (from S2_UNFREEZE_BLOCKS env)"
        )
    epochs = s2_cfg["epochs"]
    patience = s2_cfg["early_stop_patience"]
    warmup_epochs = s2_cfg["warmup_epochs"]
    if _hlr := os.environ.get("S2_HEAD_LR"):
        head_lr = float(_hlr)
        logger.info(f"  S2: head_lr overridden to {head_lr} (from S2_HEAD_LR env)")
    if _we := os.environ.get("S2_WARMUP_EPOCHS"):
        warmup_epochs = int(_we)
        logger.info(
            f"  S2: warmup_epochs overridden to {warmup_epochs} (from S2_WARMUP_EPOCHS env)"
        )
    # Every other S2 knob could be moved from the environment except the one that sets the
    # cost. At 4.85M yeast sequences and batch 64 the configured 50 epochs is 3.8M gradient
    # steps through an unfrozen encoder, which is why a single fold runs for days.
    if _ep := os.environ.get("S2_EPOCHS"):
        epochs = int(_ep)
        logger.info(f"  S2: epochs overridden to {epochs} (from S2_EPOCHS env)")

    task_cfg = TASK_CONFIGS[task]
    head_name = f"s2f_exp1_s2_{task}_{seed}"
    num_tracks = 18 if task == "yeast" else 1
    register_s2f_head(
        head_name=head_name,
        arch="boda-flatten-512-512",
        task_mode=task_cfg["task_mode"],
        num_tracks=num_tracks,
        dropout_rate=0.1,
    )

    weights_path = _ag_weights_path()
    model = create_model_with_heads(
        "all_folds",
        heads=[head_name],
        checkpoint_path=weights_path,
        use_encoder_output=True,
        detach_backbone=False,  # allow encoder gradients for S2
    )
    num_tokens = 5 if task == "k562" else 3
    reinit_head_params(model, head_name, num_tokens=num_tokens, dim=1536, rng=seed)

    # ── Load S1 head checkpoint for warm start ────────────────────────────
    if s1_checkpoint:
        s1_path = Path(s1_checkpoint)
        # Try multiple checkpoint formats
        ckpt_path = None
        for candidate in [
            s1_path / "best_model" / "checkpoint",
            s1_path / "checkpoint",
            s1_path,
        ]:
            if candidate.exists() and candidate.is_dir():
                ckpt_path = candidate
                break
        if ckpt_path:
            import orbax.checkpoint as ocp

            checkpointer = ocp.StandardCheckpointer()
            s1_restore = checkpointer.restore(ckpt_path.resolve())
            s1_params = s1_restore[0] if isinstance(s1_restore, (tuple, list)) else s1_restore

            # Copy ALL S1 head layer weights to S2 model.
            # S1 and S2 have different head names in the flat param dict.
            # Keys look like "head/exp1_s1_k562/~predict/hidden_0" etc.
            # Find the S1 head prefix and S2 head prefix, then copy all matching layers.
            s2_params = model._params

            # Find head prefixes (everything before the sublayer name)
            s1_head_prefix = None
            s2_head_prefix = None
            for k in s1_params:
                if "exp1_s1" in k or "head_hashfrag" in k:
                    # Extract prefix: "head/exp1_s1_k562/~predict"
                    parts = k.rsplit("/", 1)
                    s1_head_prefix = parts[0] if len(parts) > 1 else k
                    break
            for k in s2_params:
                if "s2f_exp1_s2" in k or head_name in k:
                    parts = k.rsplit("/", 1)
                    s2_head_prefix = parts[0] if len(parts) > 1 else k
                    break

            if s1_head_prefix and s2_head_prefix:
                n_copied = 0
                n_skipped = 0
                for s1_key in list(s1_params.keys()):
                    if s1_key.startswith(s1_head_prefix):
                        suffix = s1_key[len(s1_head_prefix) :]
                        s2_key = s2_head_prefix + suffix
                        if s2_key in s2_params:
                            # Skip if shapes don't match (e.g. yeast output 1 vs 18)
                            # Values may be arrays or dicts of arrays — check recursively
                            s1_val = s1_params[s1_key]
                            s2_val = s2_params[s2_key]

                            def _shapes_match(a, b):
                                if hasattr(a, "shape") and hasattr(b, "shape"):
                                    return a.shape == b.shape
                                if isinstance(a, dict) and isinstance(b, dict):
                                    return all(_shapes_match(a[k], b[k]) for k in a if k in b)
                                return True  # unknown structure, assume OK

                            if not _shapes_match(s1_val, s2_val):
                                logger.info(f"  S2: Skipping {suffix} — shape mismatch")
                                n_skipped += 1
                                continue
                            s2_params[s2_key] = s1_params[s1_key]
                            n_copied += 1
                model._params = jax.device_put(s2_params)
                logger.info(
                    f"  S2: Copied {n_copied} layers from S1 '{s1_head_prefix}' "
                    f"-> S2 '{s2_head_prefix}' (warm start)"
                    + (f", skipped {n_skipped} shape mismatches" if n_skipped else "")
                )
            else:
                logger.warning(
                    f"  S2: Could not match S1 head prefix (found: {s1_head_prefix}) "
                    f"to S2 head prefix (found: {s2_head_prefix}). Falling back to cold start."
                )
        else:
            logger.warning(
                f"  S2: S1 checkpoint not found at {s1_path}; "
                "starting from random head initialization (cold start)"
            )
    else:
        logger.info("  S2: No S1 checkpoint provided; cold start")

    # Per-group optimizer: head / encoder (unfrozen blocks) / frozen
    unfreeze_set = {f"downres_block_{b}" for b in unfreeze_blocks}

    def _label_fn(path, _leaf):
        key_strs = [p.key if hasattr(p, "key") else str(p) for p in path]
        s = "/".join(str(k) for k in key_strs)
        if head_name in s:
            return "head"
        elif "sequence_encoder" in s:
            for block_name in unfreeze_set:
                if block_name in s:
                    return "encoder"
            return "frozen"
        return "frozen"

    param_labels = jax.tree_util.tree_map_with_path(_label_fn, model._params)

    # S2 optional opt-tuning env vars:
    #   S2_COSINE_LR=1 — wrap LR in cosine decay (over post-warmup steps)
    #   S2_GRAD_CLIP=<val> — global-norm grad clipping (e.g., 1.0)
    cosine_lr = bool(int(os.environ.get("S2_COSINE_LR", "0") or 0))
    grad_clip = float(os.environ.get("S2_GRAD_CLIP", "0") or 0.0)
    if cosine_lr:
        # Total post-warmup steps for decay: (epochs - warmup) * steps/epoch.
        # Mirror the 90/10 train/val split below (n_val floored at 100) so the
        # schedule length matches the actual training-set size.
        _n_total = len(sequences)
        _n_train = _n_total - max(int(_n_total * 0.1), 100)
        steps_per_epoch = max(1, _n_train // batch_size)
        post_warmup_steps = max(1, (epochs - warmup_epochs)) * steps_per_epoch
        logger.info(f"  S2: cosine LR enabled, decay over {post_warmup_steps} steps")
    if grad_clip > 0:
        logger.info(f"  S2: gradient clipping enabled (global_norm={grad_clip})")

    # During warmup: encoder gets zero updates
    def _make_optimizer(enc_lr_val: float):
        if cosine_lr and enc_lr_val > 0:
            enc_schedule = optax.cosine_decay_schedule(
                init_value=enc_lr_val, decay_steps=post_warmup_steps, alpha=0.0
            )
            head_schedule = optax.cosine_decay_schedule(
                init_value=head_lr, decay_steps=post_warmup_steps, alpha=0.0
            )
        else:
            enc_schedule = enc_lr_val
            head_schedule = head_lr
        opt = optax.multi_transform(
            {
                "head": optax.adamw(learning_rate=head_schedule, weight_decay=wd),
                "encoder": optax.adamw(learning_rate=enc_schedule, weight_decay=wd),
                "frozen": optax.set_to_zero(),
            },
            param_labels,
        )
        if grad_clip > 0:
            opt = optax.chain(optax.clip_by_global_norm(grad_clip), opt)
        return opt

    optimizer = _make_optimizer(0.0)  # start with frozen encoder (warmup)
    opt_state = optimizer.init(model._params)

    # Prepare one-hot encoding function
    mapping = {"A": 0, "C": 1, "G": 2, "T": 3}
    if task == "k562":
        from data.k562_full import MPRA_DOWNSTREAM, MPRA_UPSTREAM

        flank_5 = MPRA_UPSTREAM[-200:]
        flank_3 = MPRA_DOWNSTREAM[:200]

        def _encode_one(seq_str: str) -> np.ndarray:
            seq_str = seq_str.upper()
            if len(seq_str) < 200:
                pad = 200 - len(seq_str)
                seq_str = "N" * (pad // 2) + seq_str + "N" * (pad - pad // 2)
            elif len(seq_str) > 200:
                start = (len(seq_str) - 200) // 2
                seq_str = seq_str[start : start + 200]
            full = flank_5 + seq_str + flank_3
            out = np.zeros((600, 4), dtype=np.float32)
            for i, c in enumerate(full):
                if c in mapping:
                    out[i, mapping[c]] = 1.0
            return out
    else:
        from data.yeast import build_yeast_context

        def _encode_one(seq_str: str) -> np.ndarray:
            full_str = build_yeast_context(seq_str, window=YEAST_WINDOW)
            out = np.zeros((YEAST_WINDOW, 4), dtype=np.float32)
            for i, c in enumerate(full_str):
                if c in mapping:
                    out[i, mapping[c]] = 1.0
            return out

    # Pre-encode all training sequences (one-hot, not embeddings)
    logger.info(f"  Encoding {len(sequences):,} sequences to one-hot...")
    all_onehot = np.stack([_encode_one(s) for s in sequences])

    # L2 anchor penalty (anti-catastrophic-forgetting). Adds:
    #   loss = MSE + lambda * sum((p - p_ref)^2) over UNFROZEN params (frozen ones
    #   contribute 0 since their LR is 0 via multi_transform).
    # Reference params are the S1-merged params at S2 start.
    l2_anchor_lambda = float(os.environ.get("S2_L2_ANCHOR_LAMBDA", "0") or 0.0)
    if l2_anchor_lambda > 0:
        ref_params = jax.tree.map(lambda x: x, model._params)
        logger.info(f"  S2: L2-anchor regularization enabled (lambda={l2_anchor_lambda})")

    @jax.jit
    def train_step(params, current_opt_state, seqs, targets):
        def loss_func(p):
            preds = model._predict(
                p,
                model._state,
                seqs,
                jnp.zeros(len(seqs), dtype=jnp.int32),
                requested_outputs=[head_name],
                negative_strand_mask=jnp.zeros(len(seqs), dtype=bool),
                strand_reindexing=None,
            )[head_name]
            if task == "yeast" and preds.ndim == 2 and preds.shape[-1] > 1:
                pred = jnp.mean(preds, axis=-1)
            else:
                pred = jnp.squeeze(preds, axis=-1) if preds.ndim > 1 else preds
            mse = jnp.mean((pred - targets) ** 2)
            if l2_anchor_lambda > 0:
                diffs = jax.tree.map(lambda c, r: jnp.sum((c - r) ** 2), p, ref_params)
                l2 = jax.tree_util.tree_reduce(lambda x, y: x + y, diffs, 0.0)
                return mse + l2_anchor_lambda * l2
            return mse

        loss, grads = jax.value_and_grad(loss_func)(params)
        updates, next_opt_state = optimizer.update(grads, current_opt_state, params)
        return optax.apply_updates(params, updates), next_opt_state, loss

    @jax.jit
    def predict_step(params, seqs):
        preds = model._predict(
            params,
            model._state,
            seqs,
            jnp.zeros(len(seqs), dtype=jnp.int32),
            requested_outputs=[head_name],
            negative_strand_mask=jnp.zeros(len(seqs), dtype=bool),
            strand_reindexing=None,
        )[head_name]
        if task == "yeast" and preds.ndim == 2 and preds.shape[-1] > 1:
            pred = jnp.mean(preds, axis=-1)
        else:
            pred = jnp.squeeze(preds, axis=-1) if preds.ndim > 1 else preds
        return pred

    # ── Split into train/val for proper early stopping ──────────────────
    n_total = len(sequences)
    val_frac = 0.1
    rng_split = np.random.default_rng(seed)
    perm_split = rng_split.permutation(n_total)
    n_val = max(int(n_total * val_frac), 100)
    val_idx = perm_split[:n_val]
    train_idx = perm_split[n_val:]
    train_onehot = all_onehot[train_idx]
    train_labels = labels[train_idx]
    val_onehot = all_onehot[val_idx]
    val_labels_np = labels[val_idx]
    n_train = len(train_idx)
    logger.info(f"  S2: train={n_train}, val={n_val}")

    # ── Augmentation helpers (matching alphagenome_FT_MPRA) ─────────────
    max_shift_aug = s2_cfg.get("max_shift", 15) if task == "k562" else 0

    def _rc_onehot_batch(x):
        """Reverse complement batch of one-hot (B, L, 4+)."""
        rc = x[:, ::-1, :]
        rc = rc.at[:, :, :4].set(rc[:, :, [3, 2, 1, 0]])
        return rc

    def _shift_onehot_batch(x, max_shift):
        """Random circular shift of one-hot batch (B, L, 4), 50% probability.

        Safe here because ``_encode_one`` already pads each 200bp payload
        with 200bp of MPRA upstream + 200bp downstream flanking context
        (total L=600), so ``jnp.roll`` at ``max_shift=15`` wraps real
        flanking content rather than payload bases. For bare-payload
        training pipelines (e.g. the pre-flight students in
        ``scripts/preflight/run_single.py``), this would be wrong — see
        ``models/training.py::_shift_augment_batch`` for the
        adapter-aware sliding-window crop variant.
        """
        if max_shift <= 0:
            return x
        shift = np.random.randint(-max_shift, max_shift + 1)
        if shift != 0:
            return jnp.roll(x, shift, axis=1)
        return x

    logger.info(
        f"  S2 augmentation: RC (50%), shift ±{max_shift_aug}bp (50%)"
        if max_shift_aug > 0
        else "  S2 augmentation: RC (50%), no shift"
    )

    # ── Training loop with val-Pearson early stopping ─────────────────
    rng_perm = np.random.default_rng(seed + 1)
    best_val_pearson = -float("inf")
    best_params = jax.device_get(model._params)
    patience_counter = 0

    for epoch in range(epochs):
        # Switch from warmup to full S2 after warmup_epochs
        # Keep optimizer state to avoid disruption — just update LR schedule
        if epoch == warmup_epochs:
            logger.info(f"  S2: Unfreezing encoder blocks {unfreeze_blocks} (epoch {epoch + 1})")
            optimizer = _make_optimizer(encoder_lr)
            opt_state = optimizer.init(model._params)

        perm = rng_perm.permutation(n_train)
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            seqs = jnp.array(train_onehot[idx])
            # Augmentation matching alphagenome_FT_MPRA:
            # RC (50% prob) + shift ±max_shift (50% prob)
            if np.random.rand() > 0.5:
                seqs = _rc_onehot_batch(seqs)
            if max_shift_aug > 0 and np.random.rand() > 0.5:
                seqs = _shift_onehot_batch(seqs, max_shift_aug)
            targets = jnp.array(train_labels[idx])
            model._params, opt_state, loss = train_step(model._params, opt_state, seqs, targets)

        # ── Validation: RC-averaged Pearson ───────────────────────────
        val_preds = []
        for i in range(0, n_val, 64):
            batch_v = jnp.array(val_onehot[i : i + 64])
            p_fwd = predict_step(model._params, batch_v)
            p_rc = predict_step(model._params, _rc_onehot_batch(batch_v))
            p_avg = (np.array(p_fwd) + np.array(p_rc)) / 2.0
            val_preds.append(p_avg.reshape(-1))
        val_preds = np.concatenate(val_preds)

        from scipy.stats import pearsonr as _pr

        val_pearson = float(_pr(val_preds, val_labels_np)[0]) if np.std(val_preds) > 0 else 0.0

        if val_pearson > best_val_pearson:
            best_val_pearson = val_pearson
            best_params = jax.device_get(model._params)
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience and epoch >= warmup_epochs:
                logger.info(
                    f"  AG S2 early stop at epoch {epoch + 1} "
                    f"(best val Pearson={best_val_pearson:.4f})"
                )
                break

        if epoch % 5 == 0 or epoch == epochs - 1:
            logger.info(f"  S2 epoch {epoch + 1}: val_pearson={val_pearson:.4f}")

        # Periodic snapshot saving for stopping-point analysis. Triggered by
        # AG_S2_SNAPSHOT_DIR + AG_S2_SNAPSHOT_EVERY env vars. Snapshots written
        # to {AG_S2_SNAPSHOT_DIR}/epoch_{N}/checkpoint.
        _snap_dir = os.environ.get("AG_S2_SNAPSHOT_DIR")
        _snap_every = int(os.environ.get("AG_S2_SNAPSHOT_EVERY", "0") or 0)
        if _snap_dir and _snap_every > 0 and (epoch + 1) % _snap_every == 0:
            from pathlib import Path as _Path

            import orbax.checkpoint as ocp

            _snap_path = _Path(_snap_dir) / f"epoch_{epoch + 1}"
            _snap_path.mkdir(parents=True, exist_ok=True)
            _ckpt_path = (_snap_path / "checkpoint").resolve()
            try:
                _cur_params = jax.device_get(model._params)
                _ckpter = ocp.StandardCheckpointer()
                _ckpter.save(_ckpt_path, _cur_params, force=True)
                logger.info(f"  S2 snapshot saved: {_ckpt_path} (val={val_pearson:.4f})")
            except Exception as _e:
                logger.warning(f"  S2 snapshot save failed at epoch {epoch + 1}: {_e}")

    logger.info(f"  S2 best val Pearson: {best_val_pearson:.4f}")

    # Return a SequenceModel wrapper using best params with RC averaging
    class _AGS2Student(SequenceModel):
        _frozen_params = best_params  # expose for checkpoint saving

        def predict(self, seqs: list[str]) -> np.ndarray:
            x = np.stack([_encode_one(s) for s in seqs])
            preds = []
            for i in range(0, len(seqs), 64):
                batch_x = jnp.array(x[i : i + 64])
                p_fwd = predict_step(best_params, batch_x)
                p_rc = predict_step(best_params, _rc_onehot_batch(batch_x))
                p_avg = (np.array(p_fwd) + np.array(p_rc)) / 2.0
                preds.append(p_avg.reshape(-1))
            return np.concatenate(preds)

    return _AGS2Student()


# ---------------------------------------------------------------------------
# Student training
# ---------------------------------------------------------------------------


def _train_student(
    task: str,
    student_type: str,
    sequences: list[str],
    labels: np.ndarray,
    lr: float,
    batch_size: int,
    seed: int,
    pre_encoded_embs: np.ndarray | None = None,
    ensemble_size: int = 5,
    epochs: int = 80,
    early_stopping_patience: int | None = None,
    val_sequences: list[str] | None = None,
    val_labels: np.ndarray | None = None,
    shift_aug: bool = False,
    max_shift: int = 15,
    s1_checkpoint: str | None = None,
    multitask_labels: dict[str, np.ndarray] | None = None,
    block_sizes: list[int] | None = None,
    ks: int = 5,
    dropout: float = 0.0,
    pct_start: float = 0.3,
    weight_decay: float | None = None,
) -> SequenceModel:
    """Train a student model and return it."""
    is_multitask = multitask_labels is not None and student_type in (
        "dream_rnn",
        "dream_cnn",
        "legnet",
    )

    # Build multitask label array: (N, 3) with NaN for missing cell types
    if is_multitask:
        _mt_cell_types = ["k562", "hepg2", "sknsh"]
        mt_labels_arr = np.full((len(labels), 3), np.nan, dtype=np.float32)
        mt_labels_arr[:, 0] = labels  # K562 is always present as primary
        for ci, cl in enumerate(_mt_cell_types[1:], start=1):
            if cl in multitask_labels:
                cl_arr = multitask_labels[cl].astype(np.float32)
                mt_labels_arr[: len(cl_arr), ci] = cl_arr[: len(labels)]
        fit_labels = mt_labels_arr
        if val_labels is not None and val_sequences is not None:
            # Build multitask val labels too
            mt_val_arr = np.full((len(val_labels), 3), np.nan, dtype=np.float32)
            mt_val_arr[:, 0] = val_labels
            fit_val_labels = mt_val_arr
        else:
            fit_val_labels = val_labels
    else:
        fit_labels = labels
        fit_val_labels = val_labels

    if student_type == "dream_rnn":
        from models.dream_rnn_student import DREAMRNNStudent, TrainConfig

        cfg = TASK_CONFIGS[task]
        np.random.seed(seed)
        import torch

        torch.manual_seed(seed)

        student = DREAMRNNStudent(
            input_channels=cfg["input_channels"],
            sequence_length=cfg["sequence_length"],
            task_mode=cfg["task_mode"],
            ensemble_size=ensemble_size,
            multitask=is_multitask,
            train_config=TrainConfig(
                batch_size=batch_size,
                lr=lr,
                lr_lstm=lr,
                epochs=epochs,
                early_stopping_patience=early_stopping_patience,
                shift_aug=shift_aug,
                max_shift=max_shift,
            ),
        )
        student.fit(sequences, fit_labels, val_sequences=val_sequences, val_labels=fit_val_labels)
        return student
    elif student_type in ("alphagenome_k562_s1", "alphagenome_yeast_s1"):
        return _train_ag_s1_student(
            task,
            sequences,
            labels,
            lr,
            batch_size,
            seed,
            pre_encoded_embs=pre_encoded_embs,
        )
    elif student_type == "alphagenome_k562_s1_multitask":
        return _train_ag_s1_student(
            task,
            sequences,
            labels,
            lr,
            batch_size,
            seed,
            pre_encoded_embs=pre_encoded_embs,
            multitask_labels=multitask_labels,
        )
    elif student_type == "dream_cnn":
        from models.dream_cnn_student import DREAMCNNStudent
        from models.dream_cnn_student import TrainConfig as CNNTrainConfig

        cfg = TASK_CONFIGS[task]
        np.random.seed(seed)
        import torch

        torch.manual_seed(seed)

        student = DREAMCNNStudent(
            in_channels=4,  # DREAM-CNN uses 4-channel one-hot (no RC flag)
            sequence_length=cfg["sequence_length"],
            task_mode=cfg["task_mode"],
            ensemble_size=ensemble_size,
            multitask=is_multitask,
            train_config=CNNTrainConfig(
                batch_size=batch_size,
                lr=lr,
                epochs=epochs,
                early_stopping_patience=early_stopping_patience,
                shift_aug=shift_aug,
                max_shift=max_shift,
            ),
        )
        student.fit(sequences, fit_labels, val_sequences=val_sequences, val_labels=fit_val_labels)
        return student
    elif student_type == "dream_attn":
        from models.dream_attn_student import DREAMAttnStudent
        from models.dream_attn_student import TrainConfig as ATTNTrainConfig

        cfg = TASK_CONFIGS[task]
        np.random.seed(seed)
        import torch

        torch.manual_seed(seed)

        student = DREAMAttnStudent(
            input_channels=cfg["input_channels"],
            sequence_length=cfg["sequence_length"],
            task_mode=cfg["task_mode"],
            ensemble_size=ensemble_size,
            multitask=is_multitask,
            train_config=ATTNTrainConfig(
                batch_size=batch_size,
                lr=lr,
                epochs=epochs,
                early_stopping_patience=early_stopping_patience,
                shift_aug=shift_aug,
                max_shift=max_shift,
            ),
        )
        student.fit(sequences, fit_labels, val_sequences=val_sequences, val_labels=fit_val_labels)
        return student
    elif student_type == "legnet":
        from models.legnet_student import LegNetStudent
        from models.legnet_student import TrainConfig as LegNetTrainConfig

        cfg = TASK_CONFIGS[task]
        np.random.seed(seed)
        import torch

        torch.manual_seed(seed)

        _tc_kwargs: dict = dict(
            batch_size=batch_size,
            lr=lr,
            epochs=epochs,
            early_stopping_patience=early_stopping_patience,
            shift_aug=shift_aug,
            max_shift=max_shift,
            pct_start=pct_start,
        )
        if weight_decay is not None:
            _tc_kwargs["weight_decay"] = weight_decay
        student = LegNetStudent(
            in_channels=4,  # LegNet uses 4-channel one-hot (no RC flag)
            sequence_length=cfg["sequence_length"],
            task_mode=cfg["task_mode"],
            ensemble_size=ensemble_size,
            multitask=is_multitask,
            block_sizes=block_sizes,
            ks=ks,
            dropout=dropout,
            train_config=LegNetTrainConfig(**_tc_kwargs),
        )
        student.fit(sequences, fit_labels, val_sequences=val_sequences, val_labels=fit_val_labels)
        return student
    elif student_type in ("alphagenome_k562_s2", "alphagenome_yeast_s2"):
        return _train_ag_s2_student(
            task,
            sequences,
            labels,
            lr,
            batch_size,
            seed,
            s1_checkpoint=s1_checkpoint,
        )
    else:
        raise ValueError(f"Unknown student type: {student_type}")


def _save_student_checkpoint(student: Any, student_type: str, run_dir: Path) -> None:
    """Save student model checkpoint.

    Supports DREAM-RNN/CNN (PyTorch) and AG S1/S2 (JAX/orbax).
    """
    if student_type in ("dream_rnn", "dream_cnn", "dream_attn", "legnet"):
        import torch

        ckpt_path = run_dir / "best_model.pt"
        state = {
            "student_type": student_type,
            "ensemble_size": len(student.models),
            "model_state_dicts": [m.state_dict() for m in student.models],
        }
        torch.save(state, ckpt_path)
        logger.info(f"    Saved checkpoint to {ckpt_path}")

    elif student_type in (
        "alphagenome_k562_s1",
        "alphagenome_k562_s1_multitask",
        "alphagenome_yeast_s1",
        "alphagenome_k562_s2",
        "alphagenome_yeast_s2",
    ):
        # Save JAX params via orbax for S1→S2 warm start
        try:
            import orbax.checkpoint as ocp

            ckpt_dir = (run_dir / "best_model" / "checkpoint").resolve()
            if hasattr(student, "_frozen_params"):
                # Remove existing checkpoint dir — orbax refuses to save if it exists
                # and also refuses if we pre-create it with mkdir
                import shutil

                if ckpt_dir.exists():
                    shutil.rmtree(ckpt_dir)
                # Create PARENT dir only; let orbax create the checkpoint dir itself
                ckpt_dir.parent.mkdir(parents=True, exist_ok=True)
                checkpointer = ocp.StandardCheckpointer()
                checkpointer.save(ckpt_dir, student._frozen_params)
                logger.info(f"    Saved AG checkpoint to {ckpt_dir}")
            else:
                logger.warning("    AG student has no _frozen_params; skipping checkpoint save")
        except Exception as e:
            logger.warning(f"    Failed to save AG checkpoint: {e}")


# ---------------------------------------------------------------------------
# Main experiment loop
# ---------------------------------------------------------------------------


def run_scaling_experiment(
    task: str,
    student_type: str,
    reservoir_name: str,
    training_sizes: list[int],
    hp_sweep: bool,
    n_replicates: int,
    output_base: Path,
    seed: int = 42,
    oracle_type: str = "default",
    ensemble_size: int = 5,
    epochs: int = 80,
    early_stopping_patience: int | None = None,
    transfer_hp_from: int | None = None,
    cell_line: str | None = None,
    chr_split: bool = False,
    include_alt_alleles: bool = False,
    lr_override: float | None = None,
    batch_size_override: int | None = None,
    save_predictions: bool = False,
    shift_aug: bool = False,
    max_shift: int = 15,
    s1_checkpoint: str | None = None,
    duplication_cutoff: float | None = None,
    multitask: bool = False,
    pool_base_dir: str | None = None,
    base_pool_path: str | None = None,
    base_n: int = 0,
    base_seed: int = 0,
    arch_sweep: bool = False,
    dropout: float = 0.0,
    pct_start: float = 0.3,
    weight_decay_override: float | None = None,
    block_sizes_override: list[int] | None = None,
    ks_override: int = 5,
) -> list[RunResult]:
    """Run one reservoir scaling experiment."""
    from evaluation.exp1_eval import evaluate_on_exp1_test_panel, evaluate_predictions

    task_cfg = TASK_CONFIGS[task]

    # Oracle-specific test set directories:
    # Default test sets use the primary oracle (AG for K562, DREAM for yeast).
    # Non-default oracle types use separate test set dirs with their own labels.
    resolved_oracle = (
        oracle_type if oracle_type != "default" else ("ag" if task == "k562" else "dream_rnn")
    )
    default_oracle = "ag" if task == "k562" else "dream_rnn"
    if resolved_oracle != default_oracle:
        test_set_dir = REPO / "data" / task / f"test_sets_{resolved_oracle}"
    else:
        test_set_dir = REPO / task_cfg["test_set_dir"]

    if not test_set_dir.exists():
        # Fall back to default test sets (AG labels for K562, DREAM for yeast).
        # This means training labels come from one oracle but test labels from another,
        # which is valid: test labels serve as a fixed ground-truth benchmark.
        fallback_dir = REPO / task_cfg["test_set_dir"]
        if fallback_dir.exists():
            logger.warning(
                f"Test set dir {test_set_dir} not found. "
                f"Falling back to default test sets: {fallback_dir}"
            )
            test_set_dir = fallback_dir
        else:
            logger.warning(
                f"Test set dir {test_set_dir} does not exist. "
                "Test evaluation will be skipped for missing NPZ files."
            )

    if pool_base_dir is not None:
        logger.info("Using pre-cached pools — skipping oracle loading (no JAX needed).")
        oracle = None
    elif oracle_type == "ground_truth":
        logger.info("Using ground-truth labels from dataset (no oracle model).")
        oracle = None
    else:
        logger.info(f"Loading oracle for task={task}, oracle_type={oracle_type}...")
        oracle = _load_oracle(task, oracle_type=oracle_type)

    # ── ISE fitness model support ─────────────────────────────────────
    # Reservoir names like "ise_maximize_dream10" or "ise_maximize_ag100"
    # use a pre-trained fitness model instead of the oracle for ISE.
    # Parse: base_ise_name = "ise_maximize", fitness_spec = "dream10"
    _ISE_FITNESS_SUFFIXES = {"dream10", "dream100", "ag10", "ag100"}

    def _parse_ise_reservoir(name: str) -> tuple[str, str | None]:
        """Return (base_reservoir_name, fitness_spec_or_None)."""
        for suffix in _ISE_FITNESS_SUFFIXES:
            if name.endswith(f"_{suffix}"):
                base = name[: -(len(suffix) + 1)]
                return base, suffix
        return name, None

    base_reservoir, ise_fitness_spec = _parse_ise_reservoir(reservoir_name)

    def _load_ise_fitness_model(spec: str):
        """Load a pre-trained ISE fitness model."""
        model_map = {
            "dream10": f"outputs/ise_fitness_models/{task}/dream_rnn_10pct",
            "dream100": f"outputs/ise_fitness_models/{task}/dream_rnn_100pct",
            "ag10": f"outputs/ise_fitness_models/{task}/ag_s1_10pct",
            "ag100": f"outputs/ise_fitness_models/{task}/ag_s1_100pct",
        }
        model_dir = REPO / model_map[spec]
        if not model_dir.exists():
            raise FileNotFoundError(
                f"ISE fitness model not found at {model_dir}. "
                "Run experiments/train_ise_fitness_models.py first."
            )

        if spec.startswith("dream"):
            return _load_dream_fitness_model(model_dir, task)
        else:
            return _load_ag_s1_fitness_model(model_dir, task)

    def _load_dream_fitness_model(model_dir: Path, task: str):
        """Load a single DREAM-RNN as ISE fitness predictor."""
        import torch

        from models.dream_rnn_student import create_dream_rnn

        task_cfg = TASK_CONFIGS[task]
        ckpt_path = model_dir / "model.pt"
        state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model = create_dream_rnn(
            input_channels=task_cfg["input_channels"],
            sequence_length=task_cfg["sequence_length"],
            task_mode=task_cfg["task_mode"],
        )
        model.load_state_dict(state["model_state_dict"])
        model.eval()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)

        from models.dream_rnn_student import DREAMRNNStudent

        # Wrap in a lightweight predictor
        wrapper = DREAMRNNStudent(
            input_channels=task_cfg["input_channels"],
            sequence_length=task_cfg["sequence_length"],
            task_mode=task_cfg["task_mode"],
            ensemble_size=1,
        )
        wrapper.models = [model]
        wrapper.device = device
        logger.info(f"Loaded DREAM-RNN ISE fitness model from {ckpt_path}")
        return wrapper

    def _load_ag_s1_fitness_model(model_dir: Path, task: str):
        """Load a single AG-S1 head as ISE fitness predictor."""
        import pickle

        params_path = model_dir / "head_params.pkl"
        with open(params_path, "rb") as f:
            trained_params = pickle.load(f)

        ag = _get_ag_model_and_encoder(task)

        class _AGS1Fitness:
            def predict(self, sequences: list[str]) -> np.ndarray:
                embs = _encode_sequences_for_ag(sequences, task, ag["encoder_fn"])
                preds = ag["head_fn"](trained_params, embs)
                return np.array(preds).squeeze()

        logger.info(f"Loaded AG-S1 ISE fitness model from {params_path}")
        return _AGS1Fitness()

    # Determine ISE fitness model (None means use oracle)
    ise_fitness_model = None
    if ise_fitness_spec is not None:
        logger.info(f"Loading ISE fitness model: {ise_fitness_spec}")
        ise_fitness_model = _load_ise_fitness_model(ise_fitness_spec)

    # Load pool for reservoir types that need base/pool sequences
    _NEEDS_POOL = {
        "genomic",
        "gc_matched",
        "dinuc_shuffle",
        "prm_1pct",
        "prm_5pct",
        "prm_10pct",
        "prm_20pct",
        "prm_50pct",
        "prm_uniform_1_10",
        "recombination_uniform",
        "recombination_2pt",
        "evoaug_structural",
        "evoaug_heavy",
        "ise_maximize",
        "ise_diverse_targets",
        "ise_target_high",
        "snv",
        "activity_stratified",
        "activity_stratified_oracle",
        "motif_density_2",
        "motif_density_3",
        "motif_density_5",
        "curriculum_easy_first",
        "curriculum_random",
        "uncertainty_guided",
        "uncertainty_balanced",
        "diversity_guided",
        "mixed_motif_snv",
        "mixed_motif_prm",
        "mixed_genomic_random",
        "mixed_genomic_dinuc_shuffle",
        "mixed_genomic_evoaug",
        "mixed_genomic_prm",
        "mixed_genomic_recombination",
        "mixed_genomic_snv",
        "motif_clustering",
        "motif_clustering_mutant",
    }
    pool_seqs, pool_labels = None, None
    _needs_pool = reservoir_name in _NEEDS_POOL or base_reservoir in _NEEDS_POOL
    if _needs_pool:
        logger.info("Loading genomic pool sequences...")
        pool_seqs, pool_labels = _load_pool_sequences(
            task,
            cell_line=cell_line,
            chr_split=chr_split,
            include_alt_alleles=include_alt_alleles,
            duplication_cutoff=duplication_cutoff,
        )
        logger.info(f"Pool size: {len(pool_seqs):,}")

    def _find_best_hp_from_results(ref_n: int) -> dict | None:
        """Find best HP config from completed results at reference N."""
        from collections import defaultdict

        ref_dir = output_base / base_reservoir / str(ref_n)
        if not ref_dir.exists():
            return None
        hp_val_rs: dict[str, list[float]] = defaultdict(list)
        hp_configs_map: dict[str, dict] = {}
        for rj in ref_dir.rglob("result.json"):
            try:
                r = json.loads(rj.read_text())
                hp_key = json.dumps(r["hp_config"], sort_keys=True)
                hp_configs_map[hp_key] = r["hp_config"]
                hp_val_rs[hp_key].append(r.get("val_pearson_r", 0.0))
            except Exception:
                continue
        if not hp_val_rs:
            return None
        best_key = max(hp_val_rs, key=lambda k: np.mean(hp_val_rs[k]))
        best_hp = hp_configs_map[best_key]
        mean_val = np.mean(hp_val_rs[best_key])
        logger.info(
            f"HP transfer from n={ref_n:,}: {best_hp} "
            f"(val_r={mean_val:.4f}, {len(hp_val_rs[best_key])} runs)"
        )
        return best_hp

    def _build_hp_configs(n_train: int) -> list[dict]:
        """Build HP grid, using faster configs for large training sizes."""
        # CLI overrides: if --lr or --batch-size given, force single config
        if lr_override is not None or batch_size_override is not None:
            base_lr = lr_override if lr_override is not None else 0.005
            base_bs = batch_size_override if batch_size_override is not None else 1024
            return [{"learning_rate": base_lr, "batch_size": base_bs}]

        if not hp_sweep:
            if student_type in ("alphagenome_k562_s2", "alphagenome_yeast_s2"):
                return [{"learning_rate": 1e-4, "batch_size": 128}]
            if student_type.startswith("alphagenome"):
                # lr=3e-4 matches grid search best for AG S1 head training
                return [{"learning_rate": 3e-4, "batch_size": 128}]
            return [{"learning_rate": 0.005, "batch_size": 1024}]

        # HP transfer: for sizes >= reference, use best HP from reference N
        if transfer_hp_from and n_train >= transfer_hp_from:
            best_hp = _find_best_hp_from_results(transfer_hp_from)
            if best_hp is not None:
                logger.info(f"Using transferred HP for n={n_train:,}: {best_hp}")
                return [best_hp]
            logger.warning(
                f"No results at n={transfer_hp_from:,} for HP transfer, falling back to grid"
            )

        # Use large-N grid for big training sizes (drops slow batch sizes)
        if n_train >= LARGE_N_THRESHOLD and student_type in HP_GRIDS_LARGE_N:
            grid = HP_GRIDS_LARGE_N[student_type]
        elif student_type in HP_GRIDS:
            grid = HP_GRIDS[student_type]
        else:
            if student_type.startswith("alphagenome"):
                return [{"learning_rate": 1e-3, "batch_size": 128}]
            return [{"learning_rate": 0.005, "batch_size": 1024}]

        configs = [dict(zip(grid.keys(), vals)) for vals in itertools.product(*grid.values())]

        # Add architecture variants for LegNet when --arch-sweep is set
        if arch_sweep and student_type == "legnet":
            expanded = []
            for arch_name, block_sizes in LEGNET_ARCH_VARIANTS.items():
                for cfg in configs:
                    expanded.append({**cfg, "block_sizes": block_sizes, "arch": arch_name})
            return expanded

        return configs

    results: list[RunResult] = []

    # ── Pre-label all training sizes to cache oracle labels ──────────────
    # When --pool-base-dir is set, use pre-cached pools from
    # generate_labeled_pools.py instead of generating + labeling on-the-fly.
    # This skips oracle loading entirely (no JAX needed → runs on V100).
    if pool_base_dir is not None:
        from scripts.generate_labeled_pools import load_pool_subset

        pool_base = Path(pool_base_dir)
        logger.info(f"Using pre-cached pools from {pool_base}")
        for n_train in training_sizes:
            label_cache_dir = output_base / reservoir_name / f"n{n_train}"
            label_cache_path = label_cache_dir / "oracle_labels.npz"
            if label_cache_path.exists():
                assert_label_cache_oracle(
                    np.load(label_cache_path, allow_pickle=True), label_cache_path, resolved_oracle
                )
                continue
            pool_path = pool_base / reservoir_name / "pool.npz"
            if not pool_path.exists():
                raise FileNotFoundError(
                    f"Cached pool not found at {pool_path}. "
                    f"Generate with: python scripts/generate_labeled_pools.py "
                    f"--oracle ag_s2 --reservoir {reservoir_name}"
                )
            # ADDITIVE SCALING CURVES. n_train is the number of RESERVOIR sequences
            # ADDED on top of a fixed genomic baseline, not the total training size.
            # Holding the baseline identical at every curve point is what makes the
            # points comparable: the only thing varying along a curve is how much
            # reservoir data was added, so the slope is attributable to the reservoir.
            # base_n=0 gives the from-scratch curve and prepends nothing.
            logger.info(f"[cached-pool] Loading n={n_train:,} from {pool_path}")
            seqs, labels = load_pool_subset(pool_path, n_train, seed=seed)
            if base_pool_path is not None and base_n > 0:
                # base_seed is deliberately independent of `seed`: the baseline must be
                # THE SAME sequences for every reservoir and every curve point, while
                # `seed` varies the reservoir subset order between replicates.
                base_seqs, base_labels = load_pool_subset(
                    Path(base_pool_path), base_n, seed=base_seed
                )
                overlap = len(set(base_seqs) & set(seqs))
                if overlap:
                    logger.warning(
                        f"[cached-pool] {overlap:,} sequences appear in BOTH the "
                        f"baseline and the added data; effective added count is "
                        f"{len(seqs) - overlap:,}, not {len(seqs):,}."
                    )
                seqs = list(base_seqs) + list(seqs)
                labels = np.concatenate([base_labels, labels])
                logger.info(
                    f"[cached-pool] additive: {base_n:,} baseline + {n_train:,} "
                    f"reservoir = {len(seqs):,} training sequences"
                )
            label_cache_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                label_cache_path,
                sequences=np.array(seqs, dtype=object),
                labels=labels,
                oracle_id=np.array(resolved_oracle),
            )
            logger.info(f"[cached-pool] Cached {len(seqs):,} labels to {label_cache_path}")
        # No oracle to free — skip directly to student training
        oracle = None

    # This allows freeing the oracle from GPU before student training,
    # which is critical when oracle (JAX AG, ~80GB) and student (PyTorch
    # DREAM, ~15GB) together exceed the 93GB H100 GPU memory.
    _ISE_TYPES_PRE = {"ise_maximize", "ise_diverse_targets", "ise_target_high"}
    _POOL_MUTAGENESIS_PRE = {
        "recombination_uniform",
        "recombination_2pt",
        "evoaug_structural",
        "evoaug_heavy",
    }
    # For ISE fitness-model variants, use the base reservoir config
    _res_config_name = base_reservoir if base_reservoir != reservoir_name else reservoir_name

    for n_train in training_sizes:
        label_cache_dir = output_base / reservoir_name / f"n{n_train}"
        label_cache_path = label_cache_dir / "oracle_labels.npz"
        if label_cache_path.exists():
            assert_label_cache_oracle(
                np.load(label_cache_path, allow_pickle=True), label_cache_path, resolved_oracle
            )
            continue  # Already cached
        logger.info(f"[pre-label] Generating + labeling n={n_train:,} for {reservoir_name}")
        label_cache_dir.mkdir(parents=True, exist_ok=True)
        _res = _load_reservoir(_res_config_name, seed=seed)
        _genomic_meta = None
        if _res_config_name == "random":
            _seqs, _ = _res.generate(n_train, task=task)
        elif _res_config_name == "dinuc_shuffle":
            _seqs, _ = _res.generate(
                n_train, task=task, method="dinuc_shuffle", reference_sequences=pool_seqs
            )
        elif _res_config_name == "genomic":
            _seqs, _genomic_meta = _res.generate(
                n_train, pool_sequences=pool_seqs, pool_labels=pool_labels
            )
        elif _res_config_name == "gc_matched":
            _seqs, _ = _res.generate(n_train, pool_sequences=pool_seqs, task=task)
        elif _res_config_name.startswith("prm") or _res_config_name == "snv":
            _seqs, _ = _res.generate(n_train, base_sequences=pool_seqs, task=task)
        elif _res_config_name in _POOL_MUTAGENESIS_PRE or _res_config_name.startswith(
            "recombination"
        ):
            _seqs, _ = _res.generate(n_train, base_sequences=pool_seqs, task=task)
        elif _res_config_name in _ISE_TYPES_PRE:
            # Use ISE fitness model if specified, otherwise oracle
            _ise_predictor = ise_fitness_model if ise_fitness_model is not None else oracle
            _seqs, _ = _res.generate(
                n_train, base_sequences=pool_seqs, task=task, student_model=_ise_predictor
            )
        elif _res_config_name == "activity_stratified":
            _seqs, _ = _res.generate(n_train, pool_sequences=pool_seqs, student_model=oracle)
        elif _res_config_name == "activity_stratified_oracle":
            _seqs, _ = _res.generate(n_train, pool_sequences=pool_seqs, pool_labels=pool_labels)
        elif _res_config_name.startswith("motif_density"):
            _seqs, _ = _res.generate(n_train, task=task)
        elif _res_config_name.startswith("motif_clustering"):
            _seqs, _ = _res.generate(n_train, pool_sequences=pool_seqs)
        elif _res_config_name.startswith("curriculum"):
            _seqs, _ = _res.generate(n_train, pool_sequences=pool_seqs, pool_labels=pool_labels)
        elif _res_config_name.startswith("uncertainty"):
            _seqs, _ = _res.generate(n_train, pool_sequences=pool_seqs, pool_labels=pool_labels)
        elif _res_config_name == "diversity_guided":
            _seqs, _ = _res.generate(n_train, pool_sequences=pool_seqs, pool_labels=pool_labels)
        elif _res_config_name.startswith("mixed_"):
            # Mixed-pool needs component samplers — load them dynamically
            from albench.reservoir.mixed_pool import MixedPoolSampler

            if isinstance(_res, MixedPoolSampler):
                component_samplers = {}
                for comp in _res.component_configs:
                    comp_name = comp["name"]
                    component_samplers[comp_name] = _load_reservoir(comp_name, seed=seed)
                _seqs, _ = _res.generate(
                    n_train,
                    task=task,
                    component_samplers=component_samplers,
                    pool_sequences=pool_seqs,
                    pool_labels=pool_labels,
                )
            else:
                _seqs, _ = _res.generate(n_train, task=task)
        else:
            _seqs, _ = _res.generate(n_train, task=task)
        if oracle_type == "ground_truth":
            # Use real dataset labels directly (from genomic reservoir metadata)
            if _res_config_name != "genomic":
                raise ValueError(
                    "ground_truth oracle requires --reservoir genomic "
                    f"(got {_res_config_name}). Non-genomic reservoirs generate "
                    "synthetic sequences that have no ground-truth labels."
                )
            _labels = _genomic_meta["original_label"].values.astype(np.float32)
        else:
            _labels = oracle.predict(_seqs)
        np.savez_compressed(
            label_cache_path,
            sequences=np.array(_seqs, dtype=object),
            labels=_labels,
            oracle_id=np.array(resolved_oracle),
        )
        logger.info(f"[pre-label] Cached {len(_seqs):,} labels to {label_cache_path}")
        del _seqs, _labels, _res

    # Free oracle from GPU to make room for student training
    logger.info("Freeing oracle model from GPU memory...")
    del oracle
    oracle = None
    import gc

    gc.collect()
    try:
        import jax

        jax.clear_caches()
        # Force JAX to release GPU memory
        backend = jax.lib.xla_bridge.get_backend()
        for buf in backend.live_buffers():
            buf.delete()
    except Exception:
        pass
    try:
        import torch

        torch.cuda.empty_cache()
    except Exception:
        pass
    logger.info("Oracle freed. Proceeding with student training from cached labels.")

    for n_train in training_sizes:
        logger.info(f"\n{'=' * 60}")
        logger.info(f"Training size: {n_train:,}")
        logger.info(f"{'=' * 60}")

        # Load sequences + labels from pre-labeling cache, or generate on the fly
        label_cache_dir = output_base / reservoir_name / f"n{n_train}"
        label_cache_dir.mkdir(parents=True, exist_ok=True)
        label_cache_path = label_cache_dir / "oracle_labels.npz"

        if label_cache_path.exists():
            # Pre-labeling phase already cached sequences + labels
            logger.info(f"Loading cached sequences + labels from {label_cache_path}")
            cached = np.load(label_cache_path, allow_pickle=True)
            sequences = cached["sequences"].tolist()
            labels = cached["labels"]
            logger.info(f"Cache hit: {len(labels):,} sequences + labels loaded")
        else:
            # No cache — generate sequences and label with oracle (must still be alive)
            if oracle is None and oracle_type != "ground_truth":
                raise RuntimeError(
                    f"No label cache at {label_cache_path} and oracle already freed. "
                    "Pre-labeling should have cached this. Delete output dir and rerun."
                )
            reservoir = _load_reservoir(reservoir_name, seed=seed)
            _POOL_MUTAGENESIS = {
                "recombination_uniform",
                "recombination_2pt",
                "evoaug_structural",
                "evoaug_heavy",
            }
            _ISE_TYPES = {"ise_maximize", "ise_diverse_targets", "ise_target_high"}

            if reservoir_name == "random":
                sequences, meta = reservoir.generate(n_train, task=task)
            elif reservoir_name == "dinuc_shuffle":
                sequences, meta = reservoir.generate(
                    n_train, task=task, method="dinuc_shuffle", reference_sequences=pool_seqs
                )
            elif reservoir_name == "genomic":
                sequences, meta = reservoir.generate(
                    n_train, pool_sequences=pool_seqs, pool_labels=pool_labels
                )
            elif reservoir_name == "gc_matched":
                sequences, meta = reservoir.generate(n_train, pool_sequences=pool_seqs, task=task)
            elif reservoir_name.startswith("prm") or reservoir_name == "snv":
                sequences, meta = reservoir.generate(n_train, base_sequences=pool_seqs, task=task)
            elif reservoir_name in _POOL_MUTAGENESIS or reservoir_name.startswith("recombination"):
                sequences, meta = reservoir.generate(n_train, base_sequences=pool_seqs, task=task)
            elif reservoir_name in _ISE_TYPES:
                sequences, meta = reservoir.generate(
                    n_train, base_sequences=pool_seqs, task=task, student_model=oracle
                )
            elif reservoir_name in (
                "motif_planted",
                "motif_grammar",
                "motif_grammar_tight",
            ):
                sequences, meta = reservoir.generate(n_train, task=task)
            elif reservoir_name.startswith("motif_clustering"):
                sequences, meta = reservoir.generate(n_train, pool_sequences=pool_seqs)
            elif reservoir_name.startswith("curriculum"):
                sequences, meta = reservoir.generate(
                    n_train, pool_sequences=pool_seqs, pool_labels=pool_labels
                )
            elif reservoir_name.startswith("uncertainty"):
                sequences, meta = reservoir.generate(
                    n_train, pool_sequences=pool_seqs, pool_labels=pool_labels
                )
            elif reservoir_name == "diversity_guided":
                sequences, meta = reservoir.generate(
                    n_train, pool_sequences=pool_seqs, pool_labels=pool_labels
                )
            elif reservoir_name.startswith("mixed_"):
                from albench.reservoir.mixed_pool import MixedPoolSampler

                if isinstance(reservoir, MixedPoolSampler):
                    component_samplers = {}
                    for comp in reservoir.component_configs:
                        comp_name = comp["name"]
                        component_samplers[comp_name] = _load_reservoir(comp_name, seed=seed)
                    sequences, meta = reservoir.generate(
                        n_train,
                        task=task,
                        component_samplers=component_samplers,
                        pool_sequences=pool_seqs,
                        pool_labels=pool_labels,
                    )
                else:
                    sequences, meta = reservoir.generate(n_train, task=task)
            else:
                sequences, meta = reservoir.generate(n_train, task=task)

            if oracle_type == "ground_truth":
                if reservoir_name != "genomic":
                    raise ValueError("ground_truth oracle requires --reservoir genomic")
                labels = meta["original_label"].values.astype(np.float32)
                logger.info(f"Using {len(labels):,} ground-truth labels from dataset.")
            else:
                logger.info(f"Labeling {len(sequences):,} sequences with oracle...")
                label_start = time.perf_counter()
                labels = oracle.predict(sequences)
                logger.info(f"Oracle labeling took {time.perf_counter() - label_start:.1f}s")
            np.savez_compressed(
                label_cache_path,
                sequences=np.array(sequences, dtype=object),
                labels=labels,
            )
            logger.info(f"Cached oracle labels to {label_cache_path}")

        # Validation split
        if chr_split and oracle_type == "ground_truth" and task == "k562":
            # Use proper chromosome-based val split (chr19+21+X)
            from data.k562 import K562Dataset

            val_label_col = CELL_LINE_LABEL_COLUMNS.get(cell_line or "k562", "K562_log2FC")
            val_ds = K562Dataset(
                data_path=str(REPO / "data" / "k562"),
                split="val",
                label_column=val_label_col,
                include_alt_alleles=include_alt_alleles,
            )
            train_seqs = list(sequences)
            train_labels = labels
            val_seqs = list(val_ds.sequences)
            val_labels = val_ds.labels.astype(np.float32)
            logger.info(
                f"Chr-split: using dedicated val (chr19+21+X): "
                f"{len(val_seqs):,} val, {len(train_seqs):,} train"
            )
        else:
            # Default: 10% random holdout from generated data
            n_val = max(100, int(0.1 * n_train))
            rng = np.random.default_rng(seed)
            val_idx = rng.choice(len(sequences), size=n_val, replace=False)
            train_mask = np.ones(len(sequences), dtype=bool)
            train_mask[val_idx] = False
            train_seqs = [sequences[i] for i in range(len(sequences)) if train_mask[i]]
            train_labels = labels[train_mask]
            val_seqs = [sequences[i] for i in val_idx]
            val_labels = labels[val_idx]

        # Pre-encode embeddings once for AG S1 (avoid redundant encoder passes)
        train_embs_cached = None
        if student_type in (
            "alphagenome_k562_s1",
            "alphagenome_k562_s1_multitask",
            "alphagenome_yeast_s1",
        ):
            if student_type == "alphagenome_k562_s1_multitask":
                ag = _get_ag_model_and_encoder_multitask(task)
            else:
                ag = _get_ag_model_and_encoder(task)
            logger.info(f"  Pre-encoding {len(train_seqs):,} training sequences for AG S1...")
            enc_start = time.perf_counter()
            train_embs_cached = _encode_sequences_for_ag(train_seqs, task, ag["encoder_fn"])
            logger.info(
                f"  Pre-encoding took {time.perf_counter() - enc_start:.1f}s, "
                f"shape={train_embs_cached.shape}"
            )

        # Load multitask labels for multitask students
        multitask_train_labels = None
        _is_multitask_run = task == "k562" and (
            student_type == "alphagenome_k562_s1_multitask" or multitask
        )
        if _is_multitask_run:
            from data.k562 import K562Dataset

            mt_labels = {}
            for cl, col in CELL_LINE_LABEL_COLUMNS.items():
                cl_ds = K562Dataset(
                    data_path=str(REPO / "data" / "k562"),
                    split="train",
                    label_column=col,
                    include_alt_alleles=include_alt_alleles,
                )
                mt_labels[cl] = cl_ds.labels.astype(np.float32)
            # Subset to the same train indices used for the primary labels
            # train_seqs was built from pool_seqs which matches the K562Dataset ordering
            # For genomic reservoir with ground_truth, labels come directly from the dataset
            # For other reservoirs, sequences may not match the dataset order, so we need
            # to match by sequence identity
            if oracle_type == "ground_truth" and reservoir_name == "genomic":
                # Labels are aligned with pool_seqs; use the same train_mask/indices
                if chr_split:
                    # chr-split: train_seqs = all sequences, labels already aligned
                    multitask_train_labels = mt_labels
                else:
                    # Random holdout: need to apply same mask
                    multitask_train_labels = {cl: arr[train_mask] for cl, arr in mt_labels.items()}
            else:
                # For non-ground-truth oracles, the sequences come from a reservoir
                # and the oracle provides single-task labels. Multitask makes most
                # sense with ground_truth labels from the dataset.
                logger.warning(
                    "Multitask training with non-ground-truth oracle: only the primary "
                    "cell line will have valid labels. Other tracks will be NaN."
                )
                # Build labels aligned with train_seqs by matching to pool
                pool_seq_to_idx = {s: i for i, s in enumerate(pool_seqs)}
                for cl in mt_labels:
                    aligned = np.full(len(train_seqs), np.nan, dtype=np.float32)
                    for j, s in enumerate(train_seqs):
                        pool_idx = pool_seq_to_idx.get(s)
                        if pool_idx is not None:
                            aligned[j] = mt_labels[cl][pool_idx]
                    mt_labels[cl] = aligned
                multitask_train_labels = mt_labels

        hp_configs = _build_hp_configs(n_train)
        # Filter out configs where batch_size > training samples (causes 0 steps with drop_last)
        actual_n_train = len(train_seqs)
        hp_configs = [hp for hp in hp_configs if hp["batch_size"] <= actual_n_train]
        logger.info(f"HP configs for n={n_train:,}: {len(hp_configs)} configs")

        best_hp = None
        best_val_r = -1.0

        for hp_idx, hp in enumerate(hp_configs):
            hp_val_rs = []

            for rep in range(n_replicates):
                rep_seed = seed + rep * 1000 + hp_idx * 100
                run_dir = (
                    output_base / reservoir_name / f"n{n_train}" / f"hp{hp_idx}" / f"seed{rep_seed}"
                )
                run_dir.mkdir(parents=True, exist_ok=True)

                # Skip if result already exists (resume-friendly)
                result_path = run_dir / "result.json"
                if result_path.exists():
                    logger.info(
                        f"  Skipping completed: HP {hp_idx + 1}/{len(hp_configs)}, "
                        f"rep {rep + 1}/{n_replicates} ({result_path})"
                    )
                    try:
                        cached_result = json.loads(result_path.read_text())
                        hp_val_rs.append(cached_result.get("val_pearson_r", 0.0))
                    except (json.JSONDecodeError, KeyError):
                        pass
                    continue

                arch_str = f", arch={hp['arch']}" if "arch" in hp else ""
                logger.info(
                    f"  HP {hp_idx + 1}/{len(hp_configs)}, "
                    f"rep {rep + 1}/{n_replicates}, "
                    f"lr={hp['learning_rate']}, bs={hp['batch_size']}{arch_str}"
                )

                run_start = time.perf_counter()
                try:
                    student = _train_student(
                        task=task,
                        student_type=student_type,
                        sequences=train_seqs,
                        labels=train_labels,
                        lr=hp["learning_rate"],
                        batch_size=hp["batch_size"],
                        seed=rep_seed,
                        pre_encoded_embs=train_embs_cached,
                        ensemble_size=ensemble_size,
                        epochs=epochs,
                        early_stopping_patience=early_stopping_patience,
                        val_sequences=val_seqs,
                        val_labels=val_labels,
                        shift_aug=shift_aug,
                        max_shift=max_shift,
                        s1_checkpoint=s1_checkpoint,
                        multitask_labels=multitask_train_labels,
                        block_sizes=block_sizes_override or hp.get("block_sizes"),
                        ks=ks_override if ks_override != 5 else hp.get("ks", 5),
                        dropout=dropout,
                        pct_start=pct_start,
                        weight_decay=weight_decay_override,
                    )

                    # Validation evaluation
                    # For multitask students, predict() returns K562 (cell_type_idx=0)
                    # which is fine for HP selection. Multi-task eval happens at test time.
                    val_preds = student.predict(val_seqs)
                    val_r = float(np.corrcoef(val_preds, val_labels)[0, 1])
                    if np.isnan(val_r):
                        val_r = 0.0
                    hp_val_rs.append(val_r)

                    # Save model checkpoint (before test eval, so we keep it even if eval fails)
                    try:
                        _save_student_checkpoint(student, student_type, run_dir)
                    except Exception as e:
                        logger.error(f"    Checkpoint save failed: {e}")
                        logger.error(traceback.format_exc())

                    # Test evaluation (fault-tolerant: failures produce empty metrics,
                    # not a lost run)
                    test_metrics: dict[str, dict[str, float]] = {}
                    try:
                        if oracle_type == "ground_truth" and task == "k562":
                            # Evaluate directly on K562Dataset test split with correct label column
                            # Also used for chr-split to ensure test set matches split scheme
                            test_metrics = _evaluate_ground_truth_test(
                                student,
                                cell_line or "k562",
                                evaluate_predictions,
                                chr_split=chr_split,
                                include_alt_alleles=include_alt_alleles,
                            )
                        else:
                            test_metrics = evaluate_on_exp1_test_panel(student, task, test_set_dir)
                    except Exception as e:
                        logger.error(f"    Test evaluation failed: {e}")
                        logger.error(traceback.format_exc())

                    # Save predictions if requested
                    if save_predictions and student is not None:
                        try:
                            pred_arrays = {}
                            test_dir = REPO / task_cfg["test_set_dir"]
                            if task == "k562":
                                # Prefer chr-split files when chr_split=True.
                                in_file = (
                                    test_dir / "test_chr7_13_all.tsv"
                                    if chr_split
                                    else test_dir / "test_in_distribution_hashfrag.tsv"
                                )
                                snv_file = (
                                    test_dir / "test_snv_pairs.tsv"
                                    if chr_split
                                    else test_dir / "test_snv_pairs_hashfrag.tsv"
                                )
                                in_df = pd.read_csv(in_file, sep="\t")
                                pred_arrays["in_dist_pred"] = student.predict(
                                    in_df["sequence"].tolist()
                                )
                                snv_df = pd.read_csv(snv_file, sep="\t")
                                pred_arrays["snv_ref_pred"] = student.predict(
                                    snv_df["sequence_ref"].tolist()
                                )
                                pred_arrays["snv_alt_pred"] = student.predict(
                                    snv_df["sequence_alt"].tolist()
                                )
                                ood_path = test_dir / f"test_ood_designed_{cell_line or 'k562'}.tsv"
                                if ood_path.exists():
                                    ood_df = pd.read_csv(ood_path, sep="\t")
                                    pred_arrays["ood_pred"] = student.predict(
                                        ood_df["sequence"].tolist()
                                    )
                            np.savez_compressed(run_dir / "test_predictions.npz", **pred_arrays)
                            logger.info(f"    Saved predictions: {list(pred_arrays.keys())}")
                        except Exception as e:
                            logger.error(f"    Prediction saving failed: {e}")

                    wall_s = time.perf_counter() - run_start

                    best_epoch, epochs_trained = _extract_epoch_stats(student)
                    result = RunResult(
                        reservoir=reservoir_name,
                        task=task,
                        student=student_type,
                        n_train=n_train,
                        hp_config=hp,
                        seed=rep_seed,
                        val_pearson_r=val_r,
                        test_metrics=test_metrics,
                        wall_seconds=wall_s,
                        output_dir=str(run_dir),
                        best_epoch=best_epoch,
                        epochs_trained=epochs_trained,
                    )
                    results.append(result)

                    # Save result
                    (run_dir / "result.json").write_text(
                        json.dumps(asdict(result), indent=2, default=str)
                    )
                    logger.info(f"    val_r={val_r:.4f}, wall={wall_s:.1f}s")

                    # W&B logging
                    try:
                        import wandb

                        if wandb.run is not None:
                            log_data = {
                                "n_train": n_train,
                                "val/pearson_r": val_r,
                                "hp/lr": hp["learning_rate"],
                                "hp/batch_size": hp["batch_size"],
                            }
                            for tname, tmetrics in test_metrics.items():
                                for mname, mval in tmetrics.items():
                                    log_data[f"test/{tname}/{mname}"] = mval
                            wandb.log(log_data)
                    except ImportError:
                        pass

                except Exception as e:
                    logger.error(f"    FAILED: {e}")
                    logger.error(traceback.format_exc())
                    continue

            # Track best HP
            if hp_val_rs:
                mean_val_r = float(np.mean(hp_val_rs))
                if mean_val_r > best_val_r:
                    best_val_r = mean_val_r
                    best_hp = hp

        logger.info(f"  Best HP for n={n_train:,}: {best_hp}, val_r={best_val_r:.4f}")

    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description="Experiment 1.1: Reservoir scaling laws")
    parser.add_argument("--task", required=True, choices=["k562", "yeast"])
    parser.add_argument(
        "--student",
        required=True,
        choices=[
            "dream_rnn",
            "dream_cnn",
            "dream_attn",
            "legnet",
            "alphagenome_k562_s1",
            "alphagenome_k562_s1_multitask",
            "alphagenome_yeast_s1",
            "alphagenome_k562_s2",
            "alphagenome_yeast_s2",
        ],
    )
    parser.add_argument("--reservoir", nargs="+", required=True, help="Reservoir strategy name(s)")
    parser.add_argument(
        "--oracle",
        default="default",
        choices=["default", "ag", "ag_s2", "dream_rnn", "legnet", "ground_truth"],
        help="Oracle type: 'default' (AG for K562, DREAM for yeast), 'ag' (AG S1), "
        "'ag_s2' (AG S2 fine-tuned), 'dream_rnn', 'legnet', "
        "or 'ground_truth' (use real dataset labels, requires --reservoir genomic)",
    )
    parser.add_argument(
        "--cell-line",
        default=None,
        choices=["k562", "hepg2", "sknsh"],
        help="Cell line label column for K562 task (default: k562). "
        "Changes which log2FC column is used: K562_log2FC, HepG2_log2FC, or SKNSH_log2FC.",
    )
    parser.add_argument("--training-sizes", nargs="+", type=int, default=None)
    parser.add_argument("--n-replicates", type=int, default=3)
    parser.add_argument("--no-hp-sweep", action="store_true")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--ensemble-size",
        type=int,
        default=5,
        help="Number of ensemble members per DREAM-RNN student (default: 5)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=80,
        help="Max training epochs for DREAM-RNN (default: 80)",
    )
    parser.add_argument(
        "--early-stop-patience",
        type=int,
        default=None,
        help="Early stopping patience (epochs without improvement). Default: None (no early stop)",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.0,
        help="Dropout rate applied after each LegNet stage (Dropout1d). Default: 0.0 (off).",
    )
    parser.add_argument(
        "--pct-start",
        type=float,
        default=0.3,
        help="Fraction of OneCycleLR spent increasing LR (warmup). Default: 0.3.",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=None,
        help="Override weight decay for AdamW. Default: use model default (0.01).",
    )
    parser.add_argument(
        "--transfer-hp-from",
        type=int,
        default=None,
        help="Transfer best HP from this N (e.g. 50000) instead of sweeping at larger N. "
        "Reads result.json files at the reference N to find the HP with best mean val_r, "
        "then uses only that HP for all sizes >= transfer-hp-from.",
    )
    parser.add_argument(
        "--chr-split",
        action="store_true",
        help="Use chromosome-based train/test splits instead of hashFrag splits.",
    )
    parser.add_argument(
        "--include-alt-alleles",
        action="store_true",
        default=False,
        help="Include alt alleles in K562 training data (ref+alt, ~798K vs ref-only ~401K). "
        "Matches the original Malinois paper training setup.",
    )
    parser.add_argument(
        "--s1-checkpoint",
        type=str,
        default=None,
        help="Path to S1 checkpoint dir (best_model/checkpoint) for AG S2 warm start. "
        "If not provided, S2 starts from random head initialization.",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Override learning rate (forces single HP config, ignores sweep/grid).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        dest="batch_size_override",
        help="Override batch size (forces single HP config, ignores sweep/grid).",
    )
    parser.add_argument(
        "--save-predictions",
        action="store_true",
        help="Save test predictions as test_predictions.npz for scatter plots.",
    )
    parser.add_argument(
        "--duplication-cutoff",
        type=float,
        default=None,
        help="Duplicate training sequences with label >= cutoff (boda2 class balancing).",
    )
    parser.add_argument(
        "--block-sizes",
        type=str,
        default=None,
        help="Comma-separated LegNet block sizes (e.g. '256,256,128,128,64,64,32,32'). "
        "Controls depth (list length) and width (values). Default: LegNet default.",
    )
    parser.add_argument(
        "--ks",
        type=int,
        default=5,
        help="LegNet kernel size (default: 5).",
    )
    parser.add_argument(
        "--shift-aug",
        action="store_true",
        help="Enable random shift augmentation during training.",
    )
    parser.add_argument(
        "--max-shift",
        type=int,
        default=15,
        help="Maximum shift in bp for shift augmentation (default: 15).",
    )
    parser.add_argument(
        "--multitask",
        action="store_true",
        help="Train a 3-output multitask head (K562, HepG2, SknSh) instead of single-output. "
        "Automatically remaps alphagenome_k562_s1 to alphagenome_k562_s1_multitask.",
    )
    parser.add_argument(
        "--pool-base-dir",
        type=str,
        default=None,
        help="Base dir for pre-cached labeled pools (from generate_labeled_pools.py). "
        "Pool path auto-resolved as {pool_base_dir}/{reservoir}/pool.npz. "
        "When set, skips oracle loading entirely (runs on V100 without JAX).",
    )
    parser.add_argument(
        "--base-pool",
        default=None,
        help="Labelled pool.npz whose first --base-n sequences form a FIXED baseline "
        "prepended to every training set (additive scaling curves).",
    )
    parser.add_argument(
        "--base-n",
        type=int,
        default=0,
        help="How many baseline sequences to prepend (0 = from-scratch curve).",
    )
    parser.add_argument(
        "--base-seed",
        type=int,
        default=0,
        help="Permutation seed for the baseline subset, kept separate from --seed so "
        "the baseline is identical across reservoirs and curve points.",
    )
    parser.add_argument(
        "--arch-sweep",
        action="store_true",
        help="Include architecture variants in HP sweep for LegNet "
        "(narrow/default/wide block_sizes). 3 archs x 2 lr x 2 bs = 12 configs.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    # Remap student type if --multitask is set
    if args.multitask:
        if args.student == "alphagenome_k562_s1":
            args.student = "alphagenome_k562_s1_multitask"
            logger.info("--multitask: remapped student to alphagenome_k562_s1_multitask")
        elif args.student in ("dream_rnn", "dream_cnn", "dream_attn", "legnet"):
            logger.info(f"--multitask: will train {args.student} with 3-output heads")
        elif args.student != "alphagenome_k562_s1_multitask":
            parser.error(
                "--multitask is only supported with alphagenome_k562_s1, "
                "dream_rnn, dream_cnn, dream_attn, or legnet students"
            )

    training_sizes = args.training_sizes or DEFAULT_TRAINING_SIZES
    oracle_suffix = f"_{args.oracle}" if args.oracle != "default" else ""
    output_base = (
        Path(args.output_dir)
        if args.output_dir
        else (REPO / "outputs" / "exp1_1" / args.task / f"{args.student}{oracle_suffix}")
    )

    # W&B init
    try:
        import wandb

        wandb.init(
            project="albench-s2f",
            name=f"exp1_1_{args.task}_{args.student}_{'-'.join(args.reservoir)}",
            tags=["exp1", "scaling", args.task, args.student] + args.reservoir,
            group="exp1_1",
            config={
                "task": args.task,
                "student": args.student,
                "oracle": args.oracle,
                "reservoirs": args.reservoir,
                "training_sizes": training_sizes,
                "n_replicates": args.n_replicates,
                "hp_sweep": not args.no_hp_sweep,
            },
        )
        wandb.define_metric("test/*/pearson_r", step_metric="n_train")
    except (ImportError, Exception) as e:
        logger.info(f"wandb not available — skipping logging ({e})")

    all_results = []
    for reservoir_name in args.reservoir:
        logger.info(f"\n{'#' * 70}")
        logger.info(f"Reservoir: {reservoir_name}")
        logger.info(f"{'#' * 70}")

        results = run_scaling_experiment(
            task=args.task,
            student_type=args.student,
            reservoir_name=reservoir_name,
            training_sizes=training_sizes,
            hp_sweep=not args.no_hp_sweep,
            n_replicates=args.n_replicates,
            output_base=output_base,
            seed=args.seed,
            oracle_type=args.oracle,
            ensemble_size=args.ensemble_size,
            epochs=args.epochs,
            early_stopping_patience=args.early_stop_patience,
            transfer_hp_from=args.transfer_hp_from,
            cell_line=args.cell_line,
            chr_split=args.chr_split,
            include_alt_alleles=args.include_alt_alleles,
            lr_override=args.lr,
            batch_size_override=args.batch_size_override,
            save_predictions=args.save_predictions,
            shift_aug=args.shift_aug,
            max_shift=args.max_shift,
            s1_checkpoint=args.s1_checkpoint,
            duplication_cutoff=args.duplication_cutoff,
            multitask=args.multitask,
            pool_base_dir=args.pool_base_dir,
            base_pool_path=args.base_pool,
            base_n=args.base_n,
            base_seed=args.base_seed,
            arch_sweep=args.arch_sweep,
            dropout=args.dropout,
            pct_start=args.pct_start,
            weight_decay_override=args.weight_decay,
            block_sizes_override=[int(x) for x in args.block_sizes.split(",")]
            if args.block_sizes
            else None,
            ks_override=args.ks,
        )
        all_results.extend(results)

    # Save summary
    summary_dir = output_base / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    summary = [asdict(r) for r in all_results]
    (summary_dir / "all_results.json").write_text(json.dumps(summary, indent=2, default=str))
    logger.info(f"\nSaved {len(all_results)} results to {summary_dir}")

    try:
        import wandb

        if wandb.run is not None:
            wandb.finish()
    except ImportError:
        pass


if __name__ == "__main__":
    main()
