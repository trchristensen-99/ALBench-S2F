"""HP search v2 — chr-split + cached data + 10% holdout val + optional compile + TF32.

Key changes from v1:
  - Uses pre-built chr_split_cache (faster startup, no DATA-Table_S2 reload)
  - 10% random holdout from train pool serves as val (oracle-labeled, consistent
    with other reservoir strategy protocols)
  - Disables torch.compile via TrainConfig.use_compile=False to skip autotune
  - Sets torch.set_float32_matmul_precision('high') for TF32 on H100/A100
  - Eval target = chr-test genomic with ORACLE labels (primary)
    + report real labels too as secondary metric
"""

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np
import torch
from scipy.stats import pearsonr

from experiments.test_set_guards import assert_mono_snv, read_battery_provenance

# Repo root: env override first, else derived from this file's location.
# Never a literal -- the path differs on every machine that runs this.
_REPO_ROOT = Path(os.environ.get("ALBENCH_REPO") or Path(__file__).resolve().parents[1])


REPO = Path(_REPO_ROOT)
CACHE = REPO / "outputs/chr_split_cache"

# TF32 — fast on H100 with negligible accuracy loss
torch.set_float32_matmul_precision("high")


def _atomic_write_text(path: Path, text: str) -> None:
    """Write text atomically (tmp file + os.replace). A resumed job — or any
    reader — never sees a half-written checkpoint if this process is killed
    mid-write (walltime SIGKILL, preemption, node crash). os.replace is atomic
    on POSIX, so the target is always either the old file or the complete new one."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def _atomic_savez(path: Path, **arrays) -> None:
    """np.savez to a tmp .npz then atomic-replace (see _atomic_write_text)."""
    tmp = path.with_name(
        f"{path.stem}.tmp{os.getpid()}.npz"
    )  # per-process name: parallel shards writing identical labels no longer collide
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


# Canonical seed for the reserved-eval partition split. Independent of any
# data_seed so the SEARCH (load_chr_train_pool) and the fair-comparison retrain
# harness agree on exactly which pool rows are held out vs searchable.
POOL_RESERVE_SEED = 20260618


def pool_partition(n: int, reserve_frac: float) -> tuple[np.ndarray, np.ndarray]:
    """Split [0, n) into (searchable, reserved_eval) by the canonical permutation.

    The reserved-eval rows are NEVER sampled by any search data_seed, so a retrain
    drawing train+val from them is disjoint from all search data. Returns
    (searchable_idx, reserved_eval_idx); reserve_frac<=0 → (all, empty).
    """
    if reserve_frac <= 0:
        return np.arange(n), np.empty(0, dtype=int)
    perm = np.random.default_rng(POOL_RESERVE_SEED).permutation(n)
    n_reserve = int(reserve_frac * n)
    return perm[n_reserve:], perm[:n_reserve]


# ── Regime stamping (no-mixing guarantee) ──────────────────────────────────────
# Bump when the meaning of a stamped field changes so old results can be told apart.
REGIME_SCHEMA_VERSION = "v1"
BATTERY_DIR = REPO / "data/k562/test_sets_ag_s2_chrsplit"


def load_battery_provenance() -> dict:
    """Read the oracle/test-set provenance stamp written by the re-scoring pipeline.

    Returns {'oracle_id', 'test_set_version'}. Defaults to 'unstamped' until the
    battery has been re-scored + stamped (see PROVENANCE.json in BATTERY_DIR).
    Surfacing these here lets every HP result record exactly which oracle and
    test-set version produced its labels."""
    return read_battery_provenance(BATTERY_DIR)


def build_regime(args, patience: int, min_delta: float, battery_prov: dict) -> dict:
    """The training/eval regime every result in an out_dir is stamped with.

    Two runs whose regimes differ (e.g. epochs=15 vs 100, or a different oracle)
    MUST NOT be mixed in one out_dir or one deploy aggregation — their rankings
    are not comparable. The out-dir-level guard in run_search and the per-meta
    stamp downstream both key off this dict."""
    return {
        "schema_version": REGIME_SCHEMA_VERSION,
        "epochs": int(args.epochs),
        "early_stop_patience": int(patience),
        "min_delta": float(min_delta),
        "metric_for_best": "pearson_r",
        # The protocol is part of the regime key, so a directory whose numbers came from
        # the unsafe random carve can never be silently extended with chromosome-held-out
        # ones. `per_combo_10pct` is retained as the name of the broken path so old
        # regime.json files still key the same way.
        "val_protocol": (
            "reservoir_val_chr_heldout"
            if getattr(args, "reservoir_val_cache", None)
            else "per_combo_10pct"
            if getattr(args, "unsafe_random_val_carve", False)
            else "chr_val"
        ),
        "oracle_id": battery_prov["oracle_id"],
        "test_set_version": battery_prov["test_set_version"],
    }


def regime_key(regime: dict | None) -> str:
    """Stable string key for comparing two regimes. None/empty → 'legacy_unstamped'."""
    if not regime:
        return "legacy_unstamped"
    return json.dumps(regime, sort_keys=True)


# ── Data loading (cached) ─────────────────────────────────────────────────────


# A multicell-relabelled file carries one column per condition instead of a single
# oracle_labels vector. Stack them in a fixed, recorded order so column 0 means the same
# condition in every file; a single-column file is unchanged and stays 1-D.
# label_pool_multicell.py KEEPS the original oracle_labels (K562) and ADDS hepg2_label
# beside it, so a file can hold both at once. Taking oracle_labels whenever it exists
# would drop the second condition silently and train a single-output model that reported
# itself as multi-condition -- the worst shape of bug here, because it runs and the
# numbers look plausible. The test is whether a SECOND column exists, not whether
# oracle_labels does.
_EXTRA_COLS = ("hepg2_label", "sknsh_label", "cond_b_label")
_CELL_COLS = ("k562_label", "hepg2_label", "sknsh_label", "cond_a_label", "cond_b_label")
# label_pool_multicell.py writes the K562 column as `k562_label` while every pool labelled
# before it calls the same quantity `oracle_labels`, and a train pool relabelled in place
# carries both. Matching by alias is what lets a train pool keyed on `oracle_labels` and a
# val set keyed on `k562_label` be recognised as the SAME condition instead of as a
# mismatch -- or, worse, as two different conditions stacked in different orders.
_COL_ALIASES = {
    "oracle_labels": ("oracle_labels", "k562_label"),
    "k562_label": ("k562_label", "oracle_labels"),
}


def label_columns(z, fname: str, want: list[str] | None = None):
    """-> (labels, column_names). 1-D for a single-condition file, (N, C) for a multicell one.

    ``want`` pins the column order to another file's, so a train pool and its validation set
    cannot end up stacking the same conditions in a different order -- which would train
    against K562 and select on HepG2 without anything in the output saying so.
    """
    if want is not None:
        cols, missing = [], []
        for c in want:
            hit = next((a for a in _COL_ALIASES.get(c, (c,)) if a in z.files), None)
            (cols.append(hit) if hit else missing.append(c))
        if missing:
            raise SystemExit(
                f"{fname}: needs label column(s) {missing} to match the training pool, but has "
                f"{sorted(z.files)}. Re-label it with scripts/label_pool_multicell.py."
            )
        if len(cols) == 1:
            return np.asarray(z[cols[0]], np.float32), cols
        return np.stack([np.asarray(z[c], np.float32) for c in cols], 1), cols
    extra = [c for c in _EXTRA_COLS if c in z.files]
    if "oracle_labels" in z.files and not extra:
        # Single condition: unchanged, and deliberately so. Every run ever made validated
        # against this column, and switching it would make no new number comparable with
        # any old one.
        return np.asarray(z["oracle_labels"], np.float32), ["oracle_labels"]
    if extra:
        # Multi-condition. Prefer k562_label over the legacy oracle_labels when the file
        # carries both, because k562_label was produced in the SAME labelling pass as the
        # other conditions, under the same fold routing. oracle_labels was carried over from
        # whenever the file was first labelled: on chr19/21/X it is the plain ensemble mean,
        # in-sample for 8 of the oracle's 10 folds, while hepg2_label beside it is
        # out-of-fold. Mixing the two is invisible in either column on its own (they
        # correlate at 0.98) but lands as a systematic offset in their DIFFERENCE, which is
        # the quantity a cell-type-specificity run exists to measure and the one the
        # proposer is told it is scored on.
        k0 = "k562_label" if "k562_label" in z.files else "oracle_labels"
        cols = [k0] + extra
        if k0 == "k562_label" and "oracle_labels" in z.files:
            a, b = np.asarray(z[k0], np.float32), np.asarray(z["oracle_labels"], np.float32)
            fin = np.isfinite(a) & np.isfinite(b)
            r = float(np.corrcoef(a[fin], b[fin])[0, 1]) if fin.sum() > 2 else float("nan")
            print(
                f"  {fname}: using k562_label (same pass as {extra}) rather than the legacy "
                f"oracle_labels; the two agree at r={r:.4f}, mean |diff|="
                f"{np.abs(a[fin] - b[fin]).mean():.4f}"
            )
        return np.stack([np.asarray(z[c], np.float32) for c in cols], 1), cols
    cells = [c for c in _CELL_COLS if c in z.files]
    if not cells:
        raise SystemExit(
            f"{fname}: no oracle_labels and no recognised per-condition label columns "
            f"(found {sorted(z.files)})"
        )
    if len(cells) == 1:
        return np.asarray(z[cells[0]], np.float32), cells
    return np.stack([np.asarray(z[c], np.float32) for c in cells], 1), cells


def load_chr_train_pool(
    D: int | None,
    ref_only: bool | None = None,
    val_frac: float = 0.1,
    seed: int = 0,
    reservoir_cache: str | Path | None = None,
    chr_val: bool = True,
    reservoir_val_cache: str | Path | None = None,
    unsafe_random_val_carve: bool = False,
):
    """Load chr-train pool with oracle labels; validation is chromosome-segregated.

    Returns (train_seqs, train_labels, val_seqs, val_labels) — all oracle labels.

    Validation is ALWAYS held out by chromosome. The training pool is drawn from the
    non-held-out chromosomes (or from reservoir sequences derived from them) and the
    validation set is real chr19+21+X — either the canonical
    ``outputs/chr_split_cache/chr_val_ref_only.npz`` (``chr_val=True``, the default) or
    a transform-matched chr19/21/X pool passed as ``reservoir_val_cache``.

    ``chr_val=False`` used to carve 10% of the TRAINING POOL at random, which puts
    training-chromosome sequences in validation and, size to size, moved rows across
    the boundary (see the refusal below for the measurement). That path is now refused;
    ``unsafe_random_val_carve=True`` is the explicit, stamped opt-out that exists only
    to reproduce an old number, and such a run is not comparable with the study's.

    ``ref_only`` CHOOSES BETWEEN TWO CACHE FILENAMES and nothing else, so it applies only
    when no ``reservoir_cache`` is given. Passing it alongside one asserts something the
    call cannot honour -- an all-alleles pool went through a call that read
    ``ref_only=True`` -- so that combination now says so out loud instead of ignoring the
    argument, and raises under ``HP_STRICT_REF_ONLY=1``. Its default is ``None``, "not
    asserted", so a caller that passes nothing is making no claim rather than a silent one.
    """
    if reservoir_cache is not None:
        if ref_only is not None:
            _msg = (
                f"ref_only={ref_only} has NO EFFECT with reservoir_cache="
                f"{Path(reservoir_cache).name}: it only selects between "
                "chr_train_ref_only.npz and chr_train_all_alleles.npz, and neither is "
                "read here. The pool file decides which alleles are present. Drop the "
                "argument, or point reservoir_cache at a pool built the way you meant."
            )
            if os.environ.get("HP_STRICT_REF_ONLY", "").strip().lower() in (
                "1",
                "true",
                "yes",
                "on",
            ):
                raise RuntimeError(_msg)
            print(f"  WARNING {_msg}", flush=True)
        cache_path = Path(reservoir_cache)
        z = np.load(cache_path, allow_pickle=True)
        fname = cache_path.name
        # Match the RESOLVED path, not the string the caller happened to type. The
        # substring test used to run on `cache_path` as given, so the same legacy file
        # loaded without complaint through a symlink parked under a nested-looking name,
        # or as a bare relative filename run from inside k562_cumulative/ -- and it
        # loaded with HP_REQUIRE_NESTED=1 set, which is the one case the flag exists for.
        try:
            _resolved = cache_path.resolve()
        except OSError:  # pragma: no cover - a path we cannot stat is handled below
            _resolved = cache_path
        if "k562_cumulative" in str(_resolved) or "k562_cumulative" in str(cache_path):
            _why = (
                "legacy per-size pool: sizes are independent draws, NOT prefixes of one another (genomic sizes also differ in label "
                "distribution). Use outputs/grid_pools/k562_nested (canonical) or k562_reps (independent replicates)."
            )
            # Any ordinary spelling of true, not the literal "1" alone: the refusal used
            # to degrade silently to a warning for HP_REQUIRE_NESTED=true/yes/on, which
            # is how most people write it and is indistinguishable in the log from
            # having forgotten the flag.
            if os.environ.get("HP_REQUIRE_NESTED", "").strip().lower() in (
                "1",
                "true",
                "yes",
                "on",
            ):
                raise RuntimeError(f"{fname}: {_why}")
            print(f"  WARNING {fname}: {_why}", flush=True)
        # Contamination guard: refuse any reservoir cache not stamped with the
        # canonical oracle. Re-score with scripts/rescore_reservoir_cache.py.
        # Override only for deliberate ad-hoc runs via HP_ALLOW_UNSTAMPED=1.
        if os.environ.get("HP_ALLOW_UNSTAMPED") != "1":
            # Import rather than hardcode: a hardcoded id here silently rejected
            # correctly-labelled pools the moment the canonical oracle moved.
            from experiments.test_set_guards import (
                CANONICAL_ORACLE_ID,
                SUPERSEDED_ORACLE_IDS,
            )

            stamp = str(z["oracle_id"]) if "oracle_id" in z.files else "UNSTAMPED"
            if stamp != CANONICAL_ORACLE_ID:
                why = (
                    " That oracle is SUPERSEDED (its Stage-1 init leaked 90% of every "
                    "test fold), so the labels themselves are suspect -- re-score, do "
                    "not re-stamp."
                    if stamp in SUPERSEDED_ORACLE_IDS
                    else ""
                )
                raise RuntimeError(
                    f"reservoir cache {fname} has oracle_id={stamp!r}, expected "
                    f"{CANONICAL_ORACLE_ID!r}.{why} Re-score it "
                    "(scripts/rescore_reservoir_cache.py) or set HP_ALLOW_UNSTAMPED=1 "
                    "to bypass."
                )
    else:
        # None means "not asserted", and the reference-allele cache is what this has always
        # loaded when nobody said otherwise; only an explicit False asks for all alleles.
        fname = "chr_train_all_alleles.npz" if ref_only is False else "chr_train_ref_only.npz"
        z = np.load(CACHE / fname, allow_pickle=True)
    seqs = z["sequences"]
    labels, label_cols = label_columns(z, fname)
    if len(label_cols) > 1:
        print(
            f"  multi-condition pool: {len(label_cols)} columns {label_cols} "
            f"(column 0 = {label_cols[0]})"
        )
    n = len(seqs)
    _nc = 1 if labels.ndim == 1 else labels.shape[1]
    print(
        f"  Loaded {fname}: n={n:,}, cols={_nc}, "
        f"\u03bc={labels.mean():.3f} \u03c3={labels.std():.3f}"
    )

    # Reserved-eval partition (fair R×A comparison): carve a canonical tail of the
    # pool — using a FIXED seed independent of data_seed — that the SEARCH never
    # samples. The fair-comparison retrain (deployed menu / genomic-transferred /
    # native, all locked) draws its fresh train+val from that reserved tail, so it
    # is disjoint from every search seed's data (data_seed draws only overlap, they
    # are not disjoint). Off by default (frac=0 → full pool searchable, legacy).
    reserve_frac = float(os.environ.get("HP_POOL_RESERVE_EVAL_FRAC", "0") or 0)
    universe, reserved = pool_partition(n, reserve_frac)
    if reserve_frac > 0:
        print(
            f"  Reserved-eval partition: {len(reserved):,} held out "
            f"(frac={reserve_frac}); searchable universe={len(universe):,}"
        )

    if D is not None and D < len(universe):
        rng = np.random.default_rng(seed)
        # Permutation PREFIX, not rng.choice(size=D, replace=False).
        #
        # Nesting matters: for a scaling curve, the D=10k training set must be a
        # subset of the D=30k set, so that going up the curve only ADDS data. If the
        # sets are drawn independently at each D, the curve also varies in WHICH
        # sequences were drawn, which both adds noise (jagged curves) and confounds
        # the scaling effect with the sampling draw.
        #
        # Generator.choice(replace=False) does NOT guarantee this. It switches
        # algorithm with the D/N ratio, so it is nested in some regimes and not in
        # others -- measured: at N=300k it was nested for D=10k->30k but dropped
        # ~96% of the smaller set for D=2k->10k. A permutation prefix is nested by
        # construction at every size.
        pick = rng.permutation(len(universe))[:D]
        idx = universe[pick]
        seqs = seqs[idx]
        labels = labels[idx]
        print(f"  Subsampled to D={D:,}")
    elif D is not None and D > len(universe):
        seqs = seqs[universe]
        labels = labels[universe]
        print(f"  WARN: D={D:,} > searchable universe {len(universe):,}; using all searchable")

    if reservoir_val_cache is not None:
        # Held-out, transform-matched val: same reservoir transform applied to the
        # chr19/21/X backgrounds (disjoint from the chr-train pool), oracle-labeled.
        # Subsample to val_frac*D so val stays proportional to the train size.
        vpath = Path(reservoir_val_cache)
        vz = np.load(vpath, allow_pickle=True)
        if os.environ.get("HP_ALLOW_UNSTAMPED") != "1":
            vstamp = str(vz["oracle_id"]) if "oracle_id" in vz.files else "UNSTAMPED"
            if vstamp != "oracle_v3":
                raise RuntimeError(
                    f"reservoir_val_cache {vpath.name} has oracle_id={vstamp!r}, expected "
                    "'oracle_v3'. Regenerate with --oracle_id_stamp oracle_v3."
                )
        vseqs = [str(s) for s in vz["sequences"]]
        # Same conditions as the training pool, in the same order -- see the chr_val branch.
        vlabels, _ = label_columns(vz, vpath.name, want=label_cols)
        vlabels = vlabels.astype(np.float32)
        vfin = np.isfinite(vlabels)
        vfin = vfin if vfin.ndim == 1 else vfin.all(1)
        if not vfin.all():
            vseqs = [s for s, ok in zip(vseqs, vfin) if ok]
            vlabels = vlabels[vfin]
        n_val = max(1, min(len(vseqs), int(val_frac * len(seqs))))
        rng_v = np.random.default_rng(seed + 2)
        vidx = rng_v.choice(len(vseqs), size=n_val, replace=False)
        val_seqs = [vseqs[i] for i in vidx]
        val_labels = vlabels[vidx]
        train_seqs = [str(s) for s in seqs]
        train_labels = labels.astype(np.float32)
        print(
            f"  Train={len(train_seqs):,}  Val(held-out transform-matched, "
            f"{vpath.name})={len(val_seqs):,}"
        )
    elif chr_val:
        # Real chr19+21+X val with oracle labels — production-style holdout.
        # A multi-condition training pool needs a validation set with the SAME conditions.
        # chr_val_ref_only.npz is K562-only, and feeding its (N,) labels to a model that
        # predicts (N,C) cost four cells every model they tried: each one died on
        # "size of tensor a (C) must match the size of tensor b (N_val)" at the first
        # validation epoch, after the training step had already succeeded. Name the file the
        # run actually needs, rather than letting the mismatch surface as a broadcast error
        # 20 minutes into every model.
        _vname = (
            "chr_val_ref_only.npz" if len(label_cols) == 1 else "chr_val_ref_only.multicell.npz"
        )
        if not (CACHE / _vname).exists():
            raise SystemExit(
                f"a {len(label_cols)}-condition pool ({label_cols}) needs {CACHE / _vname}, which "
                f"does not exist. Build it with:\n"
                f"  python scripts/label_pool_multicell.py label --in "
                f"{CACHE / 'chr_val_ref_only.npz'} --outdir {CACHE} --mode oof\n"
                f"(oof, not ensemble: chr19/21/X is real held-out genomic sequence that 8 of the "
                f"oracle's 10 folds trained on.)"
            )
        cv = np.load(CACHE / _vname, allow_pickle=True)
        val_seqs = [str(s) for s in cv["sequences"]]
        val_labels, _vcols = label_columns(cv, _vname, want=label_cols)
        val_labels = val_labels.astype(np.float32)
        # Filter to finite labels (some real sequences have NaN oracle on bad inputs).
        # Any non-finite condition drops the whole row: the row has to stay one row.
        finite = np.isfinite(val_labels)
        finite = finite if finite.ndim == 1 else finite.all(1)
        if not finite.all():
            val_seqs = [s for s, ok in zip(val_seqs, finite) if ok]
            val_labels = val_labels[finite]
        train_seqs = [str(s) for s in seqs]
        train_labels = labels.astype(np.float32)
        print(f"  Train={len(train_seqs):,}  Val(chr19+21+X)={len(val_seqs):,}")
    elif not unsafe_random_val_carve:
        # THE RANDOM CARVE IS REFUSED. Two separate defects, one branch.
        #
        # (1) It breaks the chromosome holdout. The carve draws the validation set from
        #     the TRAINING pool, i.e. from chr1-6/8-12/14-18/20/22 -- so validation is
        #     not held out by chromosome at all, and a model is selected on the same
        #     chromosomes it trained on. chr7/chr13 are test, chr19/21/X validation, and
        #     the holdout is absolute (AGENTS.md).
        #
        # (2) It undoes the nesting the subsample above goes to such trouble to provide.
        #     The permutation prefix at D is nested by construction, but the carve
        #     re-permutes over len(seqs) == D, so a different D splits the SAME prefix at
        #     a different place. Measured on genomic_d300000.npz at seed 0: of the 9,000
        #     training rows at D=10k only 8,129 are still training rows at D=30k; the two
        #     validation sets share 126 of 1,000; and 874 of the 1,000 D=10k VALIDATION
        #     rows are D=30k TRAINING rows. A size comparison down this branch varies
        #     which data and which val set, not only how much data.
        raise SystemExit(
            "chr_val=False carves the validation set at random out of the TRAINING pool.\n"
            "  * It is not chromosome-segregated: val comes from the training chromosomes, "
            "so a model is selected on chromosomes it trained on (chr7/13 are test, "
            "chr19/21/X validation, and the holdout is absolute -- AGENTS.md).\n"
            "  * It is not nested: measured on genomic_d300000.npz seed 0, only 8,129 of "
            "9,000 D=10k training rows are still training rows at D=30k, the two val sets "
            "share 126 of 1,000, and 874 of 1,000 D=10k VALIDATION rows are D=30k "
            "TRAINING rows.\n"
            "Use the default chr_val=True (real chr19+21+X), or pass a transform-matched "
            "chr19/21/X pool as reservoir_val_cache=. To reproduce an old number from the "
            "broken path, pass unsafe_random_val_carve=True (--unsafe_random_val_carve); "
            "it is stamped into the run and is NOT comparable with the study's numbers."
        )
    else:
        # Deliberate, flagged, and not comparable -- kept only so a pre-2026-12-22 number
        # can be reproduced. See the refusal above for what is wrong with it.
        print(
            "  !!! UNSAFE RANDOM VAL CARVE: validation is drawn from the TRAINING "
            f"chromosomes ({val_frac:.0%} of D={len(seqs):,}), not held out by "
            "chromosome, and not nested across D. This run is not comparable with the "
            "study's numbers.",
            flush=True,
        )
        rng2 = np.random.default_rng(seed + 1)
        perm = rng2.permutation(len(seqs))
        n_val = int(val_frac * len(seqs))
        val_idx = perm[:n_val]
        train_idx = perm[n_val:]
        val_seqs = [str(s) for s in seqs[val_idx]]
        val_labels = labels[val_idx].astype(np.float32)
        train_seqs = [str(s) for s in seqs[train_idx]]
        train_labels = labels[train_idx].astype(np.float32)
        print(f"  Train={len(train_seqs):,}  Val(UNSAFE random carve)={len(val_seqs):,}")
    # The one invariant every val branch must satisfy. It is checked here, once, because a
    # mismatch is otherwise invisible until a model's first validation epoch -- and there it
    # reads as a bug in the model, not in the data, so it was blamed on the proposer for days.
    _tc = 1 if train_labels.ndim == 1 else train_labels.shape[1]
    _vc = 1 if val_labels.ndim == 1 else val_labels.shape[1]
    if _tc != _vc:
        raise SystemExit(
            f"train labels have {_tc} condition(s) but val labels have {_vc}; no model can be "
            f"selected against a different set of conditions than it was trained on."
        )

    # The holdout, measured rather than assumed. The chromosome filters live in the
    # SAMPLERS, and every leak this study has found got past a correct-looking filter:
    # `zoonomia` drew 7.37% of its regions from validation chromosomes while
    # `zoonomia_orthologs` did not, and `mutagenesis base=zoonomia` perturbed validation
    # CREs through a second reader of the same asset. Comparing the strings that actually
    # came back catches all of those by their effect, at one set build per run.
    from albench.core.holdouts import overlap

    n_shared, _shared = overlap(train_seqs, val_seqs)
    _tol = int(os.environ.get("HP_ALLOW_TRAIN_VAL_OVERLAP", "0") or 0)
    print(f"  train/val sequence overlap: {n_shared:,} of {len(val_seqs):,} val rows")
    if n_shared > _tol:
        raise SystemExit(
            f"{n_shared:,} of {len(val_seqs):,} validation sequences are ALSO in the "
            f"training set. Validation is chr19/21/X and training must not touch it; an "
            f"exact-string overlap means either the reservoir drew from a validation "
            f"chromosome (the zoonomia failure mode) or a derived strategy regenerated a "
            f"validation sequence. Fix the sampler, or set "
            f"HP_ALLOW_TRAIN_VAL_OVERLAP=<n> to proceed with the leak on the record."
        )
    return train_seqs, train_labels, val_seqs, val_labels


def load_chr_test_genomic():
    """Chr-test genomic ref-only sequences with oracle (eval target) + real labels (secondary)."""
    z = np.load(REPO / "data/k562/test_sets_ag_s2_chrsplit/genomic_oracle.npz", allow_pickle=True)
    seqs = [str(s) for s in z["sequences"]]
    oracle = z["oracle_mean"].astype(np.float32)
    true_label = z["true_label"].astype(np.float32)
    print(f"  Chr-test genomic: n={len(seqs):,}")
    return seqs, oracle, true_label


# Comprehensive test-set battery (all under data/k562/test_sets_ag_s2_chrsplit/)
# Each *_oracle.npz has keys: sequences (object), oracle_mean (float32).
# Generated by scripts/build_comprehensive_test_sets.py (one-time).
TEST_SET_NAMES = [
    "genomic",  # 32k chr 7+13 (canonical in-dist; loaded above too)
    "ood",  # 22k designed sequences (out-of-distribution)
    "snv",  # SNV ref/alt pairs for SNV effect prediction
    "random_32k",  # 32k uniformly random
    "gc_sweep",  # random 200bp at fixed GC bins 0.05..0.95 — probes the extreme-GC/OOD-composition regime
    "dinuc_shuffle",  # 32k dinuc-preserving shuffle of genomic
    "sub_low",
    "sub_med",
    "sub_high",
    "ins_low",
    "ins_med",
    "ins_high",
    "del_low",
    "del_med",
    "del_high",
    "translocation",
    "inversion",
]


def load_all_test_sets() -> dict:
    """Return {set_name: (sequences, oracle_labels)} for every test set that exists on disk.

    Missing or non-standard-schema sets are silently skipped so scaling_hp_search.py
    works even before the full battery is materialized (e.g. during incremental
    rollout). SNV has a paired ref/alt schema — handled separately as snv_ref and
    snv_alt sets if the file is present.
    """
    test_dir = REPO / "data/k562/test_sets_ag_s2_chrsplit"
    # Eager, loud SNV guard: a present-but-wrong SNV file must halt the run, not be
    # silently skipped by the tolerant per-set loop below (which only tolerates a
    # *missing* set during incremental rollout).
    snv_path = test_dir / "snv_oracle.npz"
    if snv_path.exists():
        assert_mono_snv(np.load(snv_path, allow_pickle=True), snv_path)
    out = {}
    for name in TEST_SET_NAMES:
        path = test_dir / f"{name}_oracle.npz"
        if not path.exists():
            # legacy "random_10k" fallback
            if name == "random_32k" and (test_dir / "random_10k_oracle.npz").exists():
                path = test_dir / "random_10k_oracle.npz"
            else:
                continue
        try:
            z = np.load(path, allow_pickle=True)
            if name == "snv":
                # paired ref/alt schema → split into 2 sets
                if "ref_sequences" not in z.files:
                    continue
                ref_seqs = [str(s) for s in z["ref_sequences"]]
                alt_seqs = [str(s) for s in z["alt_sequences"]]
                ref_lab = z["ref_mean"].astype(np.float32)
                alt_lab = z["alt_mean"].astype(np.float32)
                out["snv_ref"] = (ref_seqs, ref_lab)
                out["snv_alt"] = (alt_seqs, alt_lab)
                print(
                    f"  test set snv_ref         : n={len(ref_seqs):,}  μ={ref_lab.mean():+.3f} σ={ref_lab.std():.3f}"
                )
                print(
                    f"  test set snv_alt         : n={len(alt_seqs):,}  μ={alt_lab.mean():+.3f} σ={alt_lab.std():.3f}"
                )
                continue
            # Standard schema: sequences + oracle_mean (or oracle_labels)
            if "sequences" not in z.files:
                print(f"  [skip] {name}: no 'sequences' key (keys={z.files})")
                continue
            seqs = [str(s) for s in z["sequences"]]
            if "oracle_mean" in z.files:
                labels = z["oracle_mean"]
            elif "oracle_labels" in z.files:
                labels = z["oracle_labels"]
            else:
                print(f"  [skip] {name}: no oracle_mean/oracle_labels key")
                continue
            labels = labels.astype(np.float32)
            out[name] = (seqs, labels)
            print(
                f"  test set {name:<16s}: n={len(seqs):,}  μ={labels.mean():+.3f} σ={labels.std():.3f}"
            )
        except Exception as e:
            print(f"  [skip] {name}: error loading — {type(e).__name__}: {str(e)[:100]}")
    return out


# ── HP space ──────────────────────────────────────────────────────────────────


@dataclass
class HPConfig:
    lr: float
    batch_size: int
    conv_dropout: float
    dense_dropout: float
    n_layers: int
    width_base: int
    width_jitter: list  # per-layer multiplier in [0.5, 2.0]
    block_class: str  # {"eff", "ag", "plain"}
    ks: int  # kernel size
    pct_start: float  # OneCycleLR warmup fraction
    optimizer: str
    weight_decay: float
    use_shift_aug: bool
    shift_max: int
    use_evoaug: bool
    seed: int
    # LR-schedule axis. One of LR_SCHEDULE_CHOICES; default "plateau" keeps configs
    # that don't set it on the early-stop-correct schedule. The LLM may also put an
    # off-menu scheduler name here (or a torch class name) + an optional
    # extra["lr_schedule_kwargs"] dict — LegNetStudent builds it generically.
    lr_schedule: str = "plateau"
    width_ratio: float = (
        1.0  # final/initial width ratio: <1 shrink, 1 flat, >1 grow (canonical ~2.0)
    )
    pool_downsample: int = 0  # number of 2x MaxPool stages (0=none, 4=16x=canonical MPRA-LegNet)
    # Gradient clipping by global norm. 0 = off. Peter asked for this to be SAMPLED
    # ({0.2, 0.3, 0.5}) rather than fixed at none; it previously existed only as the
    # S2_GRAD_CLIP env var on the oracle path, so the student search never explored it.
    gradient_clip: float = 0.0
    # Free-form, off-menu axes proposed by the LLM AutoResearch strategy when
    # LLM_ALLOW_NOVEL_AXES=1. Empty for all core-axis configs. Recognized keys
    # (see EXPERIMENTAL_KNOBS) are applied to training/model; unrecognized keys
    # are recorded in the meta for human review but are inert.
    extra: dict = field(default_factory=dict)


# LR-schedule menu the fixed-axis optimizers sample from. LegNetStudent also accepts
# any other name (e.g. an off-menu torch scheduler class) and falls back to "plateau".
LR_SCHEDULE_CHOICES = [
    "plateau",  # ReduceLROnPlateau (default; correct under early stopping)
    "onecycle",  # OneCycleLR over the full epoch budget (per-batch)
    "cosine",  # CosineAnnealingLR over epochs
    "cosine_warm",  # CosineAnnealingWarmRestarts
    "step",  # StepLR
    "exponential",  # ExponentialLR
    "constant",  # no schedule
]


# ── Experimental / novel HP knobs ───────────────────────────────────────────
# Axes NOT in the core 15-D HPConfig that the LLM AutoResearch strategy may
# propose (inside an "extra" object) when LLM_ALLOW_NOVEL_AXES=1, to widen the
# diversity of trained models. Each recognized knob is validated + APPLIED to
# training/model. Any unrecognized key is RECORDED in the meta (hp.extra) for
# later human review / promotion into the formal space, but stays inert — the
# LLM cannot introduce executable code, only declarative values.
_ACTIVATIONS = {"silu", "relu", "gelu", "quickgelu", "mish", "elu"}
_LOSSES = {"mse", "huber", "smoothl1"}


def _clipf(v, lo, hi, default):
    try:
        return max(lo, min(hi, float(v)))
    except (TypeError, ValueError):
        return default


# name -> (target_group, validator).  target_group in {"train", "model", "loss"}
EXPERIMENTAL_KNOBS = {
    "use_reverse_complement": ("train", lambda v: bool(v)),
    "evoaug_intensity": (
        "train",
        lambda v: str(v).lower() if str(v).lower() in {"light", "medium", "heavy"} else "medium",
    ),
    "evoaug_prob": ("train", lambda v: _clipf(v, 0.05, 1.0, 0.5)),
    "activation": ("model", lambda v: str(v).lower() if str(v).lower() in _ACTIVATIONS else "silu"),
    "se_reduction": ("model", lambda v: int(max(2, min(16, int(v))))),
    "outer_skip_style": (
        "model",
        lambda v: str(v).lower() if str(v).lower() in {"concat", "add", "none"} else "concat",
    ),
    "skip_stride": ("model", lambda v: int(max(1, min(4, int(v))))),
    "loss": ("loss", lambda v: str(v).lower() if str(v).lower() in _LOSSES else "mse"),
    "huber_delta": ("loss", lambda v: _clipf(v, 0.1, 5.0, 1.0)),
}

# Injected into the LLM prompt only under novel-axes mode (keeps the default
# prompt byte-identical when the feature is off).
EXPERIMENTAL_KNOBS_DOC = """OPTIONAL EXPERIMENTAL AXES (beyond the 15 above) — put any of these in an "extra" object:
  use_reverse_complement : bool   — average fwd+reverse-complement loss & predictions
  evoaug_intensity       : "light"|"medium"|"heavy"  (only matters if use_evoaug=true)
  evoaug_prob            : float [0.05, 1.0]  — per-sample EvoAug apply probability
  activation             : "silu"|"relu"|"gelu"|"quickgelu"|"mish"|"elu"
  se_reduction           : int [2, 16]  — squeeze-excite bottleneck reduction factor
  loss                   : "mse"|"huber"|"smoothl1"
  huber_delta            : float [0.1, 5.0]  (only if loss is huber/smoothl1)
You MAY also invent entirely new keys inside "extra" if you have a strong, well-
reasoned idea — they will be recorded for review even though they are not yet
wired into training. Use "extra" to push model diversity further, NOT to restate
any of the 15 core axes."""


def apply_experimental_knobs(extra: dict):
    """Split a free-form `extra` dict into validated overrides.

    Returns (train_overrides, model_overrides, loss_overrides, applied, recorded_only)
    where `applied` is a list of "key=value" strings and `recorded_only` lists keys
    that were kept in the meta but not acted on (unknown to this code version)."""
    train_o, model_o, loss_o, applied, recorded = {}, {}, {}, [], []
    for k, v in (extra or {}).items():
        spec = EXPERIMENTAL_KNOBS.get(k)
        if spec is None:
            recorded.append(k)
            continue
        target, validate = spec
        val = validate(v)
        {"train": train_o, "model": model_o, "loss": loss_o}[target][k] = val
        applied.append(f"{k}={val}")
    return train_o, model_o, loss_o, applied, recorded


def _hp_to_dict(hp) -> dict:
    """asdict(hp), dropping an empty `extra` so core-axis metas stay byte-identical."""
    d = asdict(hp)
    if not d.get("extra"):
        d.pop("extra", None)
    return d


def batch_size_menu(D: int | None) -> list[int]:
    """D-aware batch_size menu (width-4 log-uniform window stepped by 2× per D-decade).

    Empirical anchors: B_crit=512 at D=30k (n=17,290), B_crit=1024 at D=300k
    (n=158); slope B_crit ∝ D^0.301. Each menu spans ¼·B_crit (val-safe but
    cost-suboptimal) to 2·B_crit (past peak val but cost-cheap — efficiency keeps
    rising past B_crit). See ~/Downloads/hp_strategy_curves/.

    DISABLED as of the constant-space decision. The D-stepped windows below were
    DISJOINT at the extremes -- at D=10k you could not sample 2048, at D=1M you could
    not sample 64 -- so the reported "batch size grows with data" trend was partly
    IMPOSED by the range rather than discovered. Worse, a search space that moves with
    D confounds the scaling curve itself: the curve would conflate "more data helps"
    with "we searched a better space at this D".

    batch_size is now the full constant menu at every D, like every other axis. Set
    HP_BS_MENU to override for an ad-hoc run. The historical windows are kept below in
    a comment purely so the change is auditable.

        D <=   5_000 -> [64, 128, 256, 512]
        D <=  50_000 -> [128, 256, 512, 1024]
        D <= 500_000 -> [256, 512, 1024, 2048]
        D >  500_000 -> [512, 1024, 2048, 4096]
    """
    return [32, 64, 128, 256, 512, 1024, 2048, 4096]


def sample_random_hp(rng: np.random.Generator, seed: int, D: int | None = None) -> HPConfig:
    n_layers = int(rng.integers(2, 13))  # 2 to 12
    # Ranges/menus overridable via env vars so launch scripts can set them per-experiment
    # (e.g. D-scaled lr/batch/width) without editing code. Defaults reproduce prior behavior.
    _wd_lo = float(np.log10(float(os.environ.get("HP_WD_MIN", "1e-6"))))
    _wd_hi = float(np.log10(float(os.environ.get("HP_WD_MAX", "1e-1"))))
    _wj_lo = float(np.log2(float(os.environ.get("HP_WJ_MIN", "0.5"))))
    _wj_hi = float(np.log2(float(os.environ.get("HP_WJ_MAX", "2.0"))))
    width_jitter = [float(2 ** rng.uniform(_wj_lo, _wj_hi)) for _ in range(n_layers)]
    _lr_lo = float(np.log10(float(os.environ.get("HP_LR_MIN", "1e-5"))))
    _lr_hi = float(np.log10(float(os.environ.get("HP_LR_MAX", "1e-2"))))
    _bs_menu_str = os.environ.get("HP_BS_MENU", "").strip()
    _bs_menu = [int(x) for x in _bs_menu_str.split(",")] if _bs_menu_str else batch_size_menu(D)
    _ks_menu_str = os.environ.get("HP_KS_MENU", "").strip()
    _ks_menu = [int(x) for x in _ks_menu_str.split(",")] if _ks_menu_str else [3, 5, 7, 9, 11]
    _ks_per_layer = os.environ.get("HP_KS_PER_LAYER", "0") == "1"
    _wb_menu_str = os.environ.get("HP_WB_MENU", "").strip()
    _wb_menu = [int(x) for x in _wb_menu_str.split(",")] if _wb_menu_str else [16, 32, 64, 128, 256]
    return HPConfig(
        lr=float(10 ** rng.uniform(_lr_lo, _lr_hi)),
        batch_size=int(rng.choice(_bs_menu)),
        conv_dropout=float(
            rng.uniform(
                float(os.environ.get("HP_CONV_DROPOUT_MIN", "0")),
                float(os.environ.get("HP_CONV_DROPOUT_MAX", "0.3")),
            )
        ),
        dense_dropout=float(
            rng.uniform(
                float(os.environ.get("HP_DENSE_DROPOUT_MIN", "0")),
                float(os.environ.get("HP_DENSE_DROPOUT_MAX", "0.5")),
            )
        ),
        n_layers=n_layers,
        width_base=int(rng.choice(_wb_menu)),
        width_jitter=width_jitter,
        block_class=str(
            rng.choice(
                os.environ["HP_BLOCK_CLASS_MENU"].split(",")
                if os.environ.get("HP_BLOCK_CLASS_MENU")
                else ["eff", "ag", "plain"]
            )
        ),
        ks=(
            [int(rng.choice(_ks_menu)) for _ in range(n_layers)]
            if _ks_per_layer
            else int(rng.choice(_ks_menu))
        ),
        pct_start=float(rng.choice([0.1, 0.2, 0.3, 0.4])),
        optimizer=str(
            rng.choice(
                os.environ["HP_OPTIMIZER_MENU"].split(",")
                if os.environ.get("HP_OPTIMIZER_MENU")
                else ["adam", "adamw", "muon"]
            )
        ),
        weight_decay=float(10 ** rng.uniform(_wd_lo, _wd_hi)),
        width_ratio=float(
            2
            ** rng.uniform(
                np.log2(float(os.environ.get("HP_WIDTH_RATIO_MIN", "0.125"))),
                np.log2(float(os.environ.get("HP_WIDTH_RATIO_MAX", "4.0"))),
            )
        ),
        pool_downsample=int(
            rng.choice(
                [int(x) for x in os.environ["HP_POOL_DOWNSAMPLE_MENU"].split(",")]
                if os.environ.get("HP_POOL_DOWNSAMPLE_MENU")
                else [0, 1, 2, 3, 4]
            )
        ),
        gradient_clip=float(
            rng.choice(
                [float(x) for x in os.environ["HP_GRAD_CLIP_MENU"].split(",")]
                if os.environ.get("HP_GRAD_CLIP_MENU")
                else [0.0, 0.2, 0.3, 0.5]
            )
        ),
        # Reverse-complement and random-shift augmentation are ALWAYS ON: settled by
        # earlier comparison, so searching them wastes budget re-deciding it. Set
        # HP_SEARCH_SHIFT_AUG=1 to make it a searched axis again.
        use_shift_aug=(
            bool(rng.random() < 0.5) if os.environ.get("HP_SEARCH_SHIFT_AUG") == "1" else True
        ),
        shift_max=int(rng.choice([5, 10, 15, 20])),
        # EvoAug is a RESERVOIR strategy in this study, not a training augmentation.
        # Leaving it on as an aug would confound "evoaug-generated data helps" with
        # "evoaug-style augmentation during training helps". Off unless explicitly asked.
        use_evoaug=(
            bool(rng.random() < 0.3) if os.environ.get("HP_SEARCH_EVOAUG") == "1" else False
        ),
        lr_schedule=str(
            rng.choice(
                os.environ["HP_LR_SCHEDULE_MENU"].split(",")
                if os.environ.get("HP_LR_SCHEDULE_MENU")
                else LR_SCHEDULE_CHOICES
            )
        ),
        seed=seed,
        extra={
            **(
                {"activation": str(rng.choice(os.environ["HP_ACTIVATION_MENU"].split(",")))}
                if os.environ.get("HP_ACTIVATION_MENU")
                else {}
            ),
            **(
                {
                    "outer_skip_style": str(
                        rng.choice(os.environ["HP_OUTER_SKIP_STYLE_MENU"].split(","))
                    )
                }
                if os.environ.get("HP_OUTER_SKIP_STYLE_MENU")
                else {}
            ),
            **(
                {
                    "skip_stride": int(
                        rng.choice([int(x) for x in os.environ["HP_SKIP_STRIDE_MENU"].split(",")])
                    )
                }
                if os.environ.get("HP_SKIP_STRIDE_MENU")
                else {}
            ),
            **(
                {
                    "lr_plateau_factor": float(
                        rng.choice(
                            [float(x) for x in os.environ["HP_LR_PLATEAU_FACTOR_MENU"].split(",")]
                        )
                    )
                }
                if os.environ.get("HP_LR_PLATEAU_FACTOR_MENU")
                else {}
            ),
        },
    )


def build_block_sizes(
    n_layers: int,
    width_base: int,
    width_jitter: list | None = None,
    width_ratio: float = 1.0,
) -> list[int]:
    """Per-layer widths as a smooth power-law in depth, times optional per-layer jitter.
    width_ratio = final/initial width ratio (continuous): <1 shrink, =1 flat, >1 grow.
    Canonical MPRA-LegNet grows ~2x (64->128) => width_ratio~2.0. Rounded to /8; cap 8x base."""
    if width_jitter is None:
        width_jitter = [1.0] * n_layers
    r = max(1e-3, float(width_ratio))
    denom = max(1, n_layers - 1)
    sizes = []
    for i in range(n_layers):
        mult = r ** (i / denom)
        jitter = width_jitter[i] if i < len(width_jitter) else 1.0
        sz = max(8, int(round(width_base * mult * jitter / 8)) * 8)
        sz = min(sz, 8 * width_base)
        sizes.append(sz)
    return sizes


def build_pool_sizes(n_stages: int, pool_downsample: int = 0) -> list | None:
    """Per-stage MaxPool factors: 2x on the first pool_downsample stages, 1x after.
    0 -> None (no pooling); 4 -> 16x total (canonical MPRA-LegNet)."""
    try:
        k = int(pool_downsample)
    except Exception:
        k = 0
    if k <= 0 or n_stages <= 0:
        return None
    k = min(k, n_stages)
    return [2] * k + [1] * (n_stages - k)


def canonical_anchor_config(D=None, seed: int = 0) -> "HPConfig":
    """Published canonical MPRA-LegNet (K562) config, used as the fixed search anchor.
    Evaluated first (round 0) so all cells start from the same principled point."""
    n_layers = 5
    return HPConfig(
        lr=0.01,
        batch_size=1024,
        conv_dropout=0.0,
        dense_dropout=0.0,
        n_layers=n_layers,
        width_base=64,
        width_jitter=[1.0] * n_layers,
        block_class="eff",
        ks=9,
        pct_start=0.3,
        optimizer="adamw",
        weight_decay=0.1,
        use_shift_aug=True,
        shift_max=10,
        use_evoaug=False,
        seed=seed,
        lr_schedule="onecycle",
        width_ratio=2.0,
        pool_downsample=4,
    )


# ── Training ──────────────────────────────────────────────────────────────────


def train_one_model(
    hp: HPConfig,
    train_seqs,
    train_labels,
    val_seqs,
    val_labels,
    test_seqs,
    epochs: int = 30,
    device: str = "cuda",
    use_compile: bool = False,
    early_stopping_patience: int = 8,
    min_delta: float = 1e-3,
    extra_test_sets: dict | None = None,
    init_from: str | None = None,
    save_state_to: str | None = None,
):
    # init_from / save_state_to enable WEIGHT transfer across D (not just HP
    # transfer): warm-init the student from a parent checkpoint of the SAME
    # architecture and fine-tune. File-path based so no tensors leak into the
    # JSON-serialised result. Both default None -> ordinary from-scratch training.
    import sys

    sys.path.insert(0, str(REPO))
    import random as _random

    from models.legnet_student import LegNetStudent, TrainConfig

    # Seed every RNG the training path can touch so a (hp, seed) pair is
    # reproducible: CPU torch, all CUDA devices (shift-aug draws from CUDA RNG in
    # training.py), global numpy, and stdlib random.
    torch.manual_seed(hp.seed)
    torch.cuda.manual_seed_all(hp.seed)
    np.random.seed(hp.seed)
    _random.seed(hp.seed)
    width_jitter = hp.width_jitter if hp.width_jitter else [1.0] * hp.n_layers
    block_sizes = build_block_sizes(
        hp.n_layers, hp.width_base, width_jitter, getattr(hp, "width_ratio", 1.0)
    )
    # Off-menu novel axes (empty unless LLM_ALLOW_NOVEL_AXES was set when proposing).
    tr_over, md_over, ls_over, applied_knobs, recorded_knobs = apply_experimental_knobs(
        getattr(hp, "extra", {}) or {}
    )
    if not hp.use_evoaug:
        # Don't let an evoaug_intensity override silently enable EvoAug.
        tr_over.pop("evoaug_intensity", None)
    if applied_knobs or recorded_knobs:
        print(
            f"  [novel-axes] applied={applied_knobs or '—'} "
            f"recorded-only(inert)={recorded_knobs or '—'}",
            flush=True,
        )
    tcfg_kwargs = dict(
        lr=hp.lr,
        batch_size=hp.batch_size,
        weight_decay=hp.weight_decay,
        epochs=epochs,
        pct_start=hp.pct_start,
        optimizer=hp.optimizer,
        evoaug_intensity="medium" if hp.use_evoaug else None,
        shift_aug=hp.use_shift_aug,
        max_shift=hp.shift_max,
        # Reverse-complement averaging is always on, for the same reason as shift:
        # settled previously, so it is a fixed part of the recipe rather than a
        # searched axis. An LLM proposal in `extra` can still override it via tr_over
        # below, which is applied after this dict.
        use_reverse_complement=True,
        gradient_clip=float(getattr(hp, "gradient_clip", 0.0) or 0.0),
        num_workers=4,
        use_compile=use_compile,
        early_stopping_patience=early_stopping_patience,
        min_delta=min_delta,
    )
    tcfg_kwargs.update(tr_over)  # use_reverse_complement / evoaug_intensity / evoaug_prob
    tcfg_kwargs.update(ls_over)  # loss / huber_delta
    train_cfg = TrainConfig(**tcfg_kwargs)
    _n_stages = max(0, len(block_sizes) - 1)
    pool_sizes = build_pool_sizes(_n_stages, getattr(hp, "pool_downsample", 0))
    student = LegNetStudent(
        task_mode="k562",
        ensemble_size=1,
        block_sizes=block_sizes,
        pool_sizes=pool_sizes,
        ks=hp.ks,
        block_class=hp.block_class,
        device=device,
        train_config=train_cfg,
        in_channels=4,
        conv_dropout=hp.conv_dropout,
        dense_dropout=hp.dense_dropout,
        **md_over,  # activation / se_reduction
    )
    if init_from:
        # Warm-init from a same-architecture parent checkpoint. strict=True so a
        # shape/key mismatch (i.e. a different arch) fails loudly rather than
        # silently training from scratch.
        sd = torch.load(init_from, map_location=device)
        student.models[0].load_state_dict(sd, strict=True)
        print(f"  [weight-transfer] warm-initialised from {init_from}", flush=True)
    t0 = time.time()
    student.fit(train_seqs, train_labels, val_sequences=val_seqs, val_labels=val_labels)
    train_time = time.time() - t0
    if save_state_to:
        Path(save_state_to).parent.mkdir(parents=True, exist_ok=True)
        torch.save(student.models[0].state_dict(), save_state_to)
        print(f"  [weight-transfer] saved parent checkpoint -> {save_state_to}", flush=True)

    val_pred = student.predict(val_seqs)
    test_pred = student.predict(test_seqs)
    val_r = float(pearsonr(val_pred, val_labels)[0])
    val_mse = float(((val_pred - val_labels) ** 2).mean())

    # Epoch diagnostics from the (single-member) training history
    epoch_diag = {}
    if student.histories:
        h = student.histories[0]
        vp = h.get("val_pearson_r", [])
        if vp:
            best_ep = int(np.argmax(vp))
            epoch_diag = {
                "best_epoch": best_ep,
                "epochs_trained": len(vp),
                "early_stopped": len(vp) < epochs,
                "best_val_pearson": float(vp[best_ep]),
                # Full per-epoch val trajectory so the stopping point can be re-examined
                # post-hoc (Pearson vs MSE criterion, plateau shape, recalibration).
                "val_trajectory": {
                    "val_pearson_r": [float(x) for x in vp],
                    "val_loss": [float(x) for x in h.get("val_loss", [])],
                    "val_spearman_r": [float(x) for x in h.get("val_spearman_r", [])],
                    "train_loss": [float(x) for x in h.get("train_loss", [])],
                },
            }

    result = {
        "val_pred": val_pred,
        "test_pred": test_pred,  # backward-compat: this is the genomic test set
        "val_pearson": val_r,
        "val_mse": val_mse,
        "train_time_sec": train_time,
        "hp": _hp_to_dict(hp),
        "block_sizes": block_sizes,
        **epoch_diag,
    }
    if applied_knobs or recorded_knobs:
        result["novel_axes"] = {"applied": applied_knobs, "recorded_only": recorded_knobs}

    # Predict on all extra test sets (comprehensive eval battery)
    if extra_test_sets:
        per_set_metrics = {}
        for set_name, (seqs, oracle_labels) in extra_test_sets.items():
            pred = student.predict(seqs)
            result[f"test_pred_{set_name}"] = pred
            # Pairwise metrics vs oracle labels (skip NaN-safe just in case)
            mask = np.isfinite(pred) & np.isfinite(oracle_labels)
            if mask.sum() >= 8:
                r = float(pearsonr(pred[mask], oracle_labels[mask])[0])
                mse = float(((pred[mask] - oracle_labels[mask]) ** 2).mean())
            else:
                r, mse = float("nan"), float("nan")
            per_set_metrics[set_name] = {"pearson": r, "mse": mse, "n": int(mask.sum())}
        result["per_set_metrics"] = per_set_metrics

    return result


# ── Multi-strategy driver ─────────────────────────────────────────────────────


def _preload_history(out_dir: Path, strategies: dict, expected_regime_key: str) -> int:
    """Seed each strategy's history from already-saved *_meta.json so a resumed
    run's suggest() calls see all prior results. Returns count of records loaded.

    Only metas whose stamped regime matches expected_regime_key are preloaded —
    a stray result from a different epoch/oracle regime must never seed history."""
    n = 0
    skipped_regime = 0
    per_strat: dict[str, tuple[list, list]] = {name: ([], []) for name in strategies}
    for meta_path in sorted(out_dir.glob("r*_meta.json")):
        try:
            meta = json.loads(meta_path.read_text())
        except Exception:
            continue
        if regime_key(meta.get("regime")) != expected_regime_key:
            skipped_regime += 1
            continue
        name = meta.get("strategy")
        if name not in per_strat or "val_pearson" not in meta:
            continue
        hp_fields = {
            k: v for k, v in meta.get("hp", {}).items() if k in HPConfig.__dataclass_fields__
        }
        per_strat[name][0].append(HPConfig(**hp_fields))
        per_strat[name][1].append(meta["val_pearson"])
        n += 1
    for name, (cs, vs) in per_strat.items():
        if cs:
            strategies[name].update(cs, vs)
            print(f"  [resume] preloaded {len(cs)} prior results into '{name}' history")
    if skipped_regime:
        print(
            f"  [resume] skipped {skipped_regime} prior result(s) from a DIFFERENT regime "
            f"(not preloaded — out_dir should hold a single regime)"
        )
    return n


def run_search(args):
    import sys

    sys.path.insert(0, str(REPO))
    from experiments.hp_strategies import get_strategy

    try:
        from experiments import llm_autoresearch  # registers llm_autoresearch strategy
    except ImportError:
        pass  # anthropic SDK not available
    try:
        from experiments.llm_autoresearch import RateLimitExceeded
    except Exception:

        class RateLimitExceeded(Exception):  # fallback: never raised w/o LLM strategy
            pass

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Regime stamp + no-mixing guard ──────────────────────────────────────
    # Resolve the effective patience/min_delta ONCE (same values used per-model
    # below) and stamp the whole run. If this out_dir already holds results from
    # a different regime, refuse to continue — mixing epoch/oracle regimes in one
    # dir silently corrupts rankings. Use a fresh out_dir per regime.
    esp = getattr(args, "early_stop_patience", None) or 15
    min_delta = getattr(args, "min_delta", 1e-3)
    battery_prov = load_battery_provenance()
    regime = build_regime(args, esp, min_delta, battery_prov)
    rk = regime_key(regime)
    regime_path = out_dir / "regime.json"
    if regime_path.exists():
        try:
            prior_regime = json.loads(regime_path.read_text())
        except Exception:
            prior_regime = None
        if regime_key(prior_regime) != rk:
            raise SystemExit(
                f"out_dir {out_dir} was created under a DIFFERENT regime:\n"
                f"  existing: {prior_regime}\n  current:  {regime}\n"
                f"Refusing to mix regimes in one dir — use a fresh --out_dir."
            )
    else:
        _atomic_write_text(regime_path, json.dumps(regime, indent=2))
    print(f"=== Regime: {regime} ===")

    print(
        f"=== Loading data (D={args.D}, ref_only={args.ref_only}, reservoir_cache={getattr(args, 'reservoir_cache', None)}, chr_val={getattr(args, 'chr_val', False)}) ==="
    )
    train_seqs, train_labels, val_seqs, val_labels = load_chr_train_pool(
        args.D,
        # Not asserted when a pool file is named: --ref_only picks between two caches, and
        # neither is read in that case. Passing it anyway is what made it look honoured.
        ref_only=None if getattr(args, "reservoir_cache", None) else args.ref_only,
        val_frac=0.1,
        seed=args.data_seed,
        reservoir_cache=getattr(args, "reservoir_cache", None),
        chr_val=getattr(args, "chr_val", True),
        reservoir_val_cache=getattr(args, "reservoir_val_cache", None),
        unsafe_random_val_carve=getattr(args, "unsafe_random_val_carve", False),
    )
    test_seqs, test_oracle, test_true = load_chr_test_genomic()

    # Load comprehensive eval battery (may be partial; missing files are skipped).
    print("=== Loading comprehensive test-set battery ===")
    all_test_sets = load_all_test_sets()
    # The "genomic" entry in all_test_sets duplicates load_chr_test_genomic — that's ok;
    # the analysis pipeline expects per-set predictions for all sets, including genomic.

    # Save labels once: legacy keys + per-set oracle labels for downstream analysis
    label_dict = {
        "val_labels": val_labels,
        "test_oracle": test_oracle,
        "test_true": test_true,
    }
    for set_name, (_, oracle_labels) in all_test_sets.items():
        label_dict[f"oracle_{set_name}"] = oracle_labels
    # Stamp the labels archive with the regime so any consumer can verify which
    # oracle/test-set version produced these labels.
    label_dict["regime_json"] = np.array(json.dumps(regime))
    _atomic_savez(out_dir / "labels.npz", **label_dict)

    # Parallel-training mode: persist training arrays once so subprocess workers
    # can mmap-load them with their own CUDA_VISIBLE_DEVICES. Re-uses cached file
    # across resumes — only re-written if missing (np.savez is content-stable).
    _worker_data_path = None
    if getattr(args, "parallel_gpus", 1) > 1:
        _worker_data_path = out_dir / "_worker_data.npz"
        if not _worker_data_path.exists():
            np.savez(
                str(_worker_data_path),
                train_seqs=train_seqs,
                train_labels=train_labels,
                val_seqs=val_seqs,
                val_labels=val_labels,
                test_seqs=test_seqs,
            )
        for name, (xseqs, xlabels) in (all_test_sets or {}).items():
            xp = out_dir / f"_worker_xset_{name}.npz"
            if not xp.exists():
                np.savez(str(xp), seqs=xseqs, labels=xlabels)
        print(
            f"[parallel] worker data cached at {_worker_data_path} (parallel_gpus={args.parallel_gpus})"
        )

    # Build strategies
    strategy_names = args.strategies.split(",")
    # D is threaded into strategies so batch_size_menu(D) is used at proposal time.
    strategies = {
        name: get_strategy(name, seed=args.hp_seed + i * 1000, D=args.D)
        for i, name in enumerate(strategy_names)
    }
    print(f"=== Strategies: {list(strategies)} ===")

    # Resume: seed strategy history from any results already on disk.
    n_preloaded = _preload_history(out_dir, strategies, rk)
    if n_preloaded:
        print(f"=== Resume: preloaded {n_preloaded} prior model results ===")

    # --- Adaptive round-stopping (knee) --------------------------------------
    # Fixed round counts waste GPU once val has plateaued. When LLM_KNEE_STOP=1,
    # --rounds becomes a CAP: after a warmup we stop early if the best
    # val_pearson seen so far has not improved by > EPS over the last PATIENCE
    # rounds. "Best so far" is read back from every meta on disk, so the signal
    # is monotonic (a max) and resume-safe — a relaunch accounts for models
    # trained in earlier launches too.
    # The knee tracks the ENSEMBLE signal (mean of the top-K individual
    # val_pearson), not best-single: an AutoResearch run is building a deployable
    # ensemble, so a single lucky model must not end the search. It is also
    # guarded by LLM_KNEE_MIN_MODELS so it can never stop before a full pool
    # exists. Default OFF — the standing decision is to run AutoResearch to full
    # rounds; efficiency comes from the per-D proposal schedule below, not from
    # truncating context. Use the knee only as a conservative safety cap.
    _knee_on = os.environ.get("LLM_KNEE_STOP", "0") == "1"
    _knee_patience = int(os.environ.get("LLM_KNEE_PATIENCE", "4"))
    _knee_eps = float(os.environ.get("LLM_KNEE_EPS", "0.002"))
    _knee_min_rounds = int(os.environ.get("LLM_KNEE_MIN_ROUNDS", "6"))
    _knee_min_models = int(os.environ.get("LLM_KNEE_MIN_MODELS", "24"))
    _knee_topk = int(os.environ.get("LLM_KNEE_TOPK", "5"))

    def _knee_signal() -> tuple[int, float]:
        """(n_models_on_disk, mean of top-K val_pearson) — a monotone-ish proxy
        for the deployable ensemble that plateaus later than best-single."""
        vals = []
        for mf in out_dir.glob("r*_meta.json"):
            if mf.name.endswith("_screen.json"):
                continue
            try:
                v = json.loads(mf.read_text()).get("val_pearson")
            except Exception:
                continue
            if isinstance(v, (int, float)):
                vals.append(float(v))
        if not vals:
            return 0, -2.0
        vals.sort(reverse=True)
        k = min(_knee_topk, len(vals))
        return len(vals), sum(vals[:k]) / k

    _knee_hist: list[float] = []

    # Per-D proposal schedule (user idea): propose MORE configs/round at small D
    # (cheap, explore widely) and FEWER as D grows (expensive). Env form:
    # LLM_PER_ROUND_BY_D="10000:5,30000:4,100000:3,300000:2". Falls back to
    # --per_strategy_per_round for any D not listed. Lets a single launcher keep
    # ensemble size matched to the cost of each scale.
    _per_round_by_d: dict[int, int] = {}
    _prbd_env = os.environ.get("LLM_PER_ROUND_BY_D", "").strip()
    if _prbd_env:
        for _tok in _prbd_env.split(","):
            if ":" in _tok:
                _dk, _nk = _tok.split(":", 1)
                try:
                    _per_round_by_d[int(_dk)] = int(_nk)
                except ValueError:
                    print(f"  [per-D] ignoring malformed token {_tok!r}", flush=True)
        if _per_round_by_d:
            print(f"  [per-D] proposal schedule = {_per_round_by_d}", flush=True)

    total = 0
    rd = -1
    for rd in range(args.rounds):
        print(f"\n=== Round {rd + 1}/{args.rounds} ===")
        # Proposal checkpoint: persist this round's configs so a resumed run reuses
        # the SAME configs (model_ids stay stable) instead of re-calling the LLM.
        proposals_path = out_dir / f"round_{rd:02d}_proposals.json"
        saved = None
        if proposals_path.exists():
            try:
                saved = json.loads(proposals_path.read_text())
            except Exception as e:
                # Corrupt/partial checkpoint (e.g. killed mid-write before atomic
                # writes landed). Don't crash-loop — discard and re-propose below.
                print(f"  [resume] proposals for round {rd} unreadable ({e}); re-proposing")
                saved = None
        if saved is not None:
            round_configs = [
                (
                    item["strategy"],
                    HPConfig(
                        **{
                            k: v
                            for k, v in item["hp"].items()
                            if k in HPConfig.__dataclass_fields__
                        }
                    ),
                )
                for item in saved
            ]
            print(f"  [resume] loaded {len(round_configs)} saved proposals for round {rd}")
        else:
            round_configs = []
            try:
                for name, strat in strategies.items():
                    n_per_strat = _per_round_by_d.get(
                        int(getattr(args, "D", 0) or 0), args.per_strategy_per_round
                    )
                    configs = strat.suggest(n_per_strat)
                    for c in configs:
                        round_configs.append((name, c))
                    print(f"  {name}: proposed {len(configs)} configs")
            except RateLimitExceeded as e:
                # FAIRNESS: never fall back to random. Checkpoint (completed models
                # are already on disk) and stop cleanly so this job can be resumed.
                print(f"\n=== RATE-LIMITED during proposal (round {rd}): {e} ===", flush=True)
                print(
                    f"=== Stopping cleanly. Re-launch the SAME command to resume "
                    f"(rounds 0..{rd - 1} done, history will be preloaded). ===",
                    flush=True,
                )
                sys.exit(42)
            if rd == 0 and int(getattr(args, "seed_anchor", 1)):
                _amode = str(getattr(args, "anchor_mode", "exploit")).lower()
                _exploit_pat = (
                    "optuna",
                    "evo_exploit",
                    "evo_adaptive",
                    "evo_knowledgeable",
                    "ray_",
                    "bohb",
                    "asha",
                    "llm_exploit",
                )
                _anchor = canonical_anchor_config(getattr(args, "D", None))
                _seeded = []
                for _nm in list(strategies.keys()):
                    if _amode == "all" or (
                        _amode == "exploit" and any(_p in _nm for _p in _exploit_pat)
                    ):
                        round_configs.insert(0, (_nm, _anchor))
                        _seeded.append(_nm)
                if _seeded:
                    print(
                        f"  [anchor] seeded canonical config (mode={_amode}) into round 0 for: {_seeded}",
                        flush=True,
                    )
            _atomic_write_text(
                proposals_path,
                json.dumps(
                    [{"strategy": n_, "hp": _hp_to_dict(c)} for n_, c in round_configs], indent=2
                ),
            )

        # MULTI-FIDELITY SCREEN (opt-in, --screen_epochs>0): cheaply train every candidate at
        # screen_epochs, keep the top screen_keep_frac by val Pearson, and full-train only those.
        # Screened-out configs are recorded as light `_screen.json` metas (resume skips them) and
        # never full-trained -- the compute saving. Sequential path only. We keep ORIGINAL indices
        # (via _keep_idx) so model_ids and resume stay aligned.
        _keep_idx = None
        if (
            getattr(args, "screen_epochs", 0)
            and args.screen_epochs > 0
            and args.screen_epochs < args.epochs
            and args.parallel_gpus <= 1
            and len(round_configs) > 2
        ):
            screened = []
            for i, (strat_name, hp) in enumerate(round_configs):
                sid = f"r{rd:02d}_{strat_name}_{i:02d}"
                full_meta = out_dir / f"{sid}_meta.json"
                scr_meta = out_dir / f"{sid}_screen.json"
                # Already full-trained (resume) -> auto-keep; already screened -> reuse score.
                if full_meta.exists():
                    try:
                        sv = json.loads(full_meta.read_text()).get("val_pearson")
                    except Exception:
                        sv = None
                    screened.append((i, strat_name, hp, sv if sv is not None else -1.0, True))
                    continue
                if scr_meta.exists():
                    try:
                        sv = json.loads(scr_meta.read_text()).get("screen_val_pearson", -1.0)
                    except Exception:
                        sv = -1.0
                    screened.append((i, strat_name, hp, float(sv), False))
                    continue
                try:
                    sr = train_one_model(
                        hp,
                        train_seqs,
                        train_labels,
                        val_seqs,
                        val_labels,
                        test_seqs,
                        epochs=args.screen_epochs,
                        use_compile=False,
                        early_stopping_patience=esp,
                        min_delta=min_delta,
                    )
                    sv = float(sr.get("val_pearson", -1.0))
                except Exception as e:
                    print(f"    [screen] {sid} errored: {e}")
                    sv = -1.0
                _atomic_write_text(
                    scr_meta,
                    json.dumps(
                        {
                            "model_id": sid,
                            "screen_val_pearson": sv,
                            "screen_epochs": args.screen_epochs,
                            "round": rd,
                        },
                        default=str,
                    ),
                )
                print(f"    [screen] {sid} val_pearson={sv:.4f} ({args.screen_epochs}ep)")
                # Freshly-screened configs must enter the ranking pool too — without
                # this append only RESUMED (pre-existing _screen.json / _meta.json)
                # configs were ever considered, so a clean run screened everything but
                # kept nothing (screened==[] -> keep_n=1, cands=[] -> kept 0/round).
                screened.append((i, strat_name, hp, sv, False))
            # keep already-full-trained + top screen_keep_frac of the rest
            keep_n = max(1, int(round(args.screen_keep_frac * len(screened))))
            fulls = [s for s in screened if s[4]]
            cands = sorted([s for s in screened if not s[4]], key=lambda s: -s[3])
            keep = fulls + cands[: max(0, keep_n - len(fulls))]
            _keep_idx = {s[0] for s in keep}
            print(
                f"  [screen] round {rd}: kept {len(keep)}/{len(round_configs)} for full training "
                f"(indices {sorted(_keep_idx)}; keep_frac={args.screen_keep_frac}, "
                f"screen_epochs={args.screen_epochs})"
            )

        # Train each config sequentially (single-GPU for now) OR in parallel
        # when --parallel_gpus > 1 (per-round configs dispatched across GPUs).
        # Track only models trained in THIS run; preloaded history already covers
        # results on disk, so re-adding them here would double-count.
        newly_trained: dict[str, tuple[list, list]] = {name: ([], []) for name in strategies}

        def _post_process_result(result, strat_name, hp, model_id):
            """Common: KB log + newly_trained update. result is a dict already
            written to disk by either the sequential path or a worker process."""
            nonlocal total
            if result.get("val_mse") is not None:
                try:
                    from experiments.hp_knowledge_base import get_kb

                    get_kb().add(
                        hp=result.get("hp", {}),
                        val_metric=result.get("val_mse"),
                        context={
                            "D": args.D,
                            "ref_only": args.ref_only,
                            "epochs": args.epochs,
                            "strategy": strat_name,
                            "round": rd,
                        },
                    )
                except Exception as e:
                    print(f"    KB log failed: {e}", flush=True)
            if "val_pearson" in result:
                newly_trained[strat_name][0].append(hp)
                newly_trained[strat_name][1].append(result["val_pearson"])
            total += 1
            print(
                f"    [{model_id}] val_pearson={result.get('val_pearson', 'ERR')}  "
                f"time={result.get('train_time_sec', 0):.1f}s"
            )

        if args.parallel_gpus > 1:
            # PARALLEL MODE: dispatch round_configs in batches of size parallel_gpus.
            # Each batch launches Popen workers with CUDA_VISIBLE_DEVICES=0..N-1.
            # Workers write meta + npz to disk; parent reads them back to update
            # strategies and the KB.
            pending = []
            for i, (strat_name, hp) in enumerate(round_configs):
                model_id = f"r{rd:02d}_{strat_name}_{i:02d}"
                meta_path = out_dir / f"{model_id}_meta.json"
                if meta_path.exists():
                    try:
                        prior_meta = json.loads(meta_path.read_text())
                    except Exception:
                        prior_meta = {}
                    if regime_key(prior_meta.get("regime")) != rk:
                        raise SystemExit(
                            f"{meta_path} exists under a different regime than the current run. "
                            f"Use a fresh --out_dir for this regime."
                        )
                    if "val_pearson" in prior_meta:
                        print(f"  [resume] skip {model_id} (already done)")
                        total += 1
                        continue
                    print(
                        f"  [resume] retry {model_id} (prior attempt errored: "
                        f"{str(prior_meta.get('error', '?'))[:80]})"
                    )
                pending.append((i, strat_name, hp, model_id))

            for batch_start in range(0, len(pending), args.parallel_gpus):
                batch = pending[batch_start : batch_start + args.parallel_gpus]
                procs = []
                for j, (i, strat_name, hp, model_id) in enumerate(batch):
                    gpu_id = j
                    worker_in = {
                        "repo": str(REPO),
                        "data_path": str(_worker_data_path),
                        "xset_names": list((all_test_sets or {}).keys()),
                        "xset_dir": str(out_dir),
                        "out_dir": str(out_dir),
                        "hp": _hp_to_dict(hp),
                        "model_id": model_id,
                        "strategy": strat_name,
                        "round": rd,
                        "regime": regime,
                        "epochs": args.epochs,
                        "esp": esp,
                        "min_delta": min_delta,
                    }
                    in_path = out_dir / f"_worker_in_{model_id}.json"
                    in_path.write_text(json.dumps(worker_in, default=str))
                    env = os.environ.copy()
                    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
                    cmd = [
                        sys.executable,
                        "-u",
                        "-m",
                        "experiments.scaling_hp_search",
                        "_train_worker",
                        str(in_path),
                    ]
                    print(
                        f"\n  [parallel gpu={gpu_id}] {model_id}: lr={hp.lr:.1e} "
                        f"bs={hp.batch_size} layers={hp.n_layers} width={hp.width_base}",
                        flush=True,
                    )
                    p = subprocess.Popen(
                        cmd,
                        env=env,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                    )
                    procs.append((p, model_id, hp, strat_name, in_path))
                for p, model_id, hp, strat_name, in_path in procs:
                    stdout, _ = p.communicate()
                    for line in (stdout or "").splitlines():
                        print(f"    [{model_id}] {line}")
                    try:
                        in_path.unlink()
                    except OSError:
                        pass
                    meta_path = out_dir / f"{model_id}_meta.json"
                    if meta_path.exists():
                        try:
                            result = json.loads(meta_path.read_text())
                        except Exception:
                            result = {"error": "post-write meta unreadable"}
                    else:
                        result = {
                            "error": f"worker exit {p.returncode}, no meta written",
                            "hp": _hp_to_dict(hp),
                        }
                        # Persist an error stub so resume retries this slot.
                        _atomic_write_text(
                            meta_path,
                            json.dumps(
                                {
                                    **result,
                                    "model_id": model_id,
                                    "strategy": strat_name,
                                    "round": rd,
                                    "regime": regime,
                                },
                                indent=2,
                                default=str,
                            ),
                        )
                    _post_process_result(result, strat_name, hp, model_id)

            # Update each strategy after the parallel round completes
            for name, strat in strategies.items():
                cs, vs = newly_trained[name]
                if cs:
                    strat.update(cs, vs)
            continue

        for i, (strat_name, hp) in enumerate(round_configs):
            # Multi-fidelity: skip configs the screen filtered out (never full-train them).
            if _keep_idx is not None and i not in _keep_idx:
                continue
            # MULTI-SEED: train each proposed config with n_seeds distinct
            # weight-init seeds (hp.seed+k). The _s{k} model_id suffix and the
            # init_seed stamp are added ONLY when n_seeds>1, so single-seed runs
            # keep origin's canonical r{rd}_{strat}_{i} naming and meta byte-for-byte.
            n_seeds = max(1, getattr(args, "n_seeds", 1))
            for _k in range(n_seeds):
                hp_k = replace(hp, seed=hp.seed + _k)
                suffix = f"_s{_k}" if n_seeds > 1 else ""
                model_id = f"r{rd:02d}_{strat_name}_{i:02d}{suffix}"
                # Skip already-completed models (resume): meta file present = attempted.
                # But a meta from a DIFFERENT regime must not be counted as done — that
                # would leave a stale-regime result masquerading as current. The out-dir
                # guard above already blocks the common case; this is defense-in-depth.
                meta_path = out_dir / f"{model_id}_meta.json"
                if meta_path.exists():
                    try:
                        prior_meta = json.loads(meta_path.read_text())
                    except Exception:
                        prior_meta = {}
                    if regime_key(prior_meta.get("regime")) != rk:
                        raise SystemExit(
                            f"{meta_path} exists under a different regime than the current run. "
                            f"Use a fresh --out_dir for this regime."
                        )
                    # A meta counts as DONE only if it carries a real result (val_pearson).
                    # An error-stub meta (written by the except branch on a transient
                    # OOM/CUDA/preemption failure) must be RETRIED on resume, not treated
                    # as complete — otherwise a single flake permanently drops that config.
                    if "val_pearson" in prior_meta:
                        print(f"  [resume] skip {model_id} (already done)")
                        total += 1
                        continue
                    print(
                        f"  [resume] retry {model_id} (prior attempt errored: "
                        f"{str(prior_meta.get('error', '?'))[:80]})"
                    )
                print(
                    f"\n  Training {model_id}: lr={hp_k.lr:.1e} bs={hp_k.batch_size} "
                    f"layers={hp_k.n_layers} width={hp_k.width_base} opt={hp_k.optimizer} seed={hp_k.seed}"
                )
                try:
                    result = train_one_model(
                        hp_k,
                        train_seqs,
                        train_labels,
                        val_seqs,
                        val_labels,
                        test_seqs,
                        epochs=args.epochs,
                        use_compile=False,
                        early_stopping_patience=esp,
                        min_delta=min_delta,
                        extra_test_sets=all_test_sets,
                    )
                except Exception as e:
                    print(f"    ERROR: {e}")
                    result = {
                        "hp": _hp_to_dict(hp_k),
                        "error": str(e),
                        "strategy": strat_name,
                        "round": rd,
                    }
                result["model_id"] = model_id
                result["strategy"] = strat_name
                result["round"] = rd
                result["regime"] = regime
                if n_seeds > 1:
                    result["init_seed"] = hp_k.seed
                _atomic_savez(
                    out_dir / f"{model_id}.npz",
                    **{k: v for k, v in result.items() if isinstance(v, np.ndarray)},
                )
                meta = {k: v for k, v in result.items() if not isinstance(v, np.ndarray)}
                # meta written LAST + atomically: it is the resume gate (its presence
                # means "model done"), so it must never exist in a partial state and
                # must not appear before its companion .npz is fully on disk.
                _atomic_write_text(
                    out_dir / f"{model_id}_meta.json", json.dumps(meta, indent=2, default=str)
                )
                # Log to global KB
                if result.get("val_mse") is not None:
                    try:
                        from experiments.hp_knowledge_base import get_kb

                        get_kb().add(
                            hp=result.get("hp", {}),
                            val_metric=result.get("val_mse"),
                            context={
                                "D": args.D,
                                "ref_only": args.ref_only,
                                "epochs": args.epochs,
                                "strategy": strat_name,
                                "round": rd,
                            },
                        )
                    except Exception as e:
                        print(f"    KB log failed: {e}", flush=True)
                if "val_pearson" in result:
                    newly_trained[strat_name][0].append(hp_k)
                    newly_trained[strat_name][1].append(result["val_pearson"])
                total += 1
                print(
                    f"    val_pearson={result.get('val_pearson', 'ERR')}  time={result.get('train_time_sec', 0):.1f}s"
                )

        # Update each strategy with ONLY this run's newly-trained results
        # (preloaded history already accounts for results from prior runs).
        for name, strat in strategies.items():
            cs, vs = newly_trained[name]
            if cs:
                strat.update(cs, vs)

        # Adaptive knee-stop (conservative safety cap; default OFF): break only
        # once the ENSEMBLE signal (mean top-K val) has plateaued AND a full pool
        # of >= LLM_KNEE_MIN_MODELS already exists, so a single lucky model can
        # never end the search and the deployable ensemble is never truncated.
        if _knee_on:
            _n_models, _ens_val = _knee_signal()
            _knee_hist.append(_ens_val)
            if (
                _n_models >= _knee_min_models
                and (rd + 1) >= _knee_min_rounds
                and len(_knee_hist) > _knee_patience
            ):
                gain = _knee_hist[-1] - _knee_hist[-1 - _knee_patience]
                print(
                    f"  [knee] n_models={_n_models} ens_top{_knee_topk}_val={_ens_val:.4f} "
                    f"gain_over_last_{_knee_patience}rd={gain:.4f} (eps={_knee_eps})",
                    flush=True,
                )
                if gain < _knee_eps:
                    print(
                        f"=== [knee] ensemble val plateaued (gain {gain:.4f} < {_knee_eps}, "
                        f"{_n_models} models) after round {rd + 1}/{args.rounds}; "
                        f"stopping early to free GPU. ===",
                        flush=True,
                    )
                    break

    # Final summary
    summary = {
        "strategies": list(strategies),
        "rounds": args.rounds,
        "rounds_run": rd + 1,
        "per_strategy_per_round": args.per_strategy_per_round,
        "total_models": total,
        "D": args.D,
        "ref_only": args.ref_only,
        "epochs": args.epochs,
        "regime": regime,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n=== Done. {total} models trained. Run aggregate_ensemble.py on {out_dir} ===")


def _train_worker_main(input_path: str) -> int:
    """Subprocess entry point for parallel training. Parent has already set
    CUDA_VISIBLE_DEVICES so this process sees only one GPU as 'cuda:0'. We do
    NOT import torch at module scope; train_one_model imports it lazily, picking
    up the right device. Reads its args from a JSON file written by the parent."""
    args_in = json.loads(Path(input_path).read_text())
    sys.path.insert(0, args_in["repo"])

    data = np.load(args_in["data_path"])
    extra_test_sets: dict = {}
    for name in args_in.get("xset_names", []):
        xpath = Path(args_in["xset_dir"]) / f"_worker_xset_{name}.npz"
        if xpath.exists():
            xd = np.load(xpath)
            extra_test_sets[name] = (xd["seqs"], xd["labels"])

    hp_fields = {k: v for k, v in args_in["hp"].items() if k in HPConfig.__dataclass_fields__}
    hp = HPConfig(**hp_fields)
    try:
        result = train_one_model(
            hp,
            data["train_seqs"],
            data["train_labels"],
            data["val_seqs"],
            data["val_labels"],
            data["test_seqs"],
            epochs=args_in["epochs"],
            use_compile=False,
            early_stopping_patience=args_in["esp"],
            min_delta=args_in["min_delta"],
            extra_test_sets=extra_test_sets or None,
        )
    except Exception as e:
        result = {"hp": args_in["hp"], "error": str(e)}

    result["model_id"] = args_in["model_id"]
    result["strategy"] = args_in["strategy"]
    result["round"] = args_in["round"]
    result["regime"] = args_in["regime"]
    out_dir = Path(args_in["out_dir"])
    _atomic_savez(
        out_dir / f"{args_in['model_id']}.npz",
        **{k: v for k, v in result.items() if isinstance(v, np.ndarray)},
    )
    meta = {k: v for k, v in result.items() if not isinstance(v, np.ndarray)}
    _atomic_write_text(
        out_dir / f"{args_in['model_id']}_meta.json",
        json.dumps(meta, indent=2, default=str),
    )
    return 0


def main():
    # Hidden subcommand: parallel-training worker. Parent dispatches via Popen
    # with CUDA_VISIBLE_DEVICES set per worker. Must be checked BEFORE argparse.
    if len(sys.argv) >= 3 and sys.argv[1] == "_train_worker":
        sys.exit(_train_worker_main(sys.argv[2]))

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--strategies",
        default="random",
        help="comma list, e.g. random,optuna_tpe,evo_single",
    )
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument(
        "--seed_anchor",
        type=int,
        default=1,
        help="1=evaluate canonical MPRA-LegNet first (round 0); 0=off",
    )
    ap.add_argument(
        "--anchor_mode",
        type=str,
        default="exploit",
        choices=["exploit", "all", "none"],
        help="which strategies get the canonical anchor at round 0",
    )
    ap.add_argument("--per_strategy_per_round", type=int, default=5)
    # Multi-fidelity screening (opt-in; 0 = off). Train each round's configs at
    # --screen_epochs first (cheap), keep the top --screen_keep_frac by val Pearson,
    # then full-train only those. ASHA-style successive halving at the round level.
    ap.add_argument("--screen_epochs", type=int, default=0)
    ap.add_argument("--screen_keep_frac", type=float, default=0.4)
    ap.add_argument("--D", type=int, default=10_000)
    ap.add_argument("--ref_only", action="store_true")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--hp_seed", type=int, default=0)
    ap.add_argument("--data_seed", type=int, default=0)
    ap.add_argument(
        "--n_seeds",
        type=int,
        default=1,
        help="Train each proposed config with N distinct weight-init seeds "
        "(hp.seed+0..hp.seed+N-1), each saved as its own model. N=1 (default) is "
        "the original single-seed behaviour with unchanged model_id naming; N>1 "
        "appends an _s{k} suffix and stamps init_seed.",
    )
    ap.add_argument(
        "--reservoir_cache",
        type=str,
        default=None,
        help="Path to a pre-generated reservoir-cache npz (sequences, oracle_labels) "
        "to use instead of chr_train_ref_only.npz. Used for non-genomic "
        "reservoir strategies (random, prm_*, evoaug_*, motif_planted, etc.). "
        "Generate with scripts/generate_reservoir_cache.py.",
    )
    ap.add_argument(
        "--chr_val",
        action="store_true",
        default=True,
        help="DEPRECATED, now the default and the only safe setting: validation is real "
        "chr19+21+X (chr_val_ref_only.npz). Kept so existing command lines keep working.",
    )
    ap.add_argument(
        "--unsafe_random_val_carve",
        action="store_true",
        help="Carve validation at random out of the TRAINING pool instead of holding out "
        "chr19/21/X. Breaks the chromosome holdout AND the nesting across D (874 of 1,000 "
        "D=10k val rows are D=30k TRAIN rows); exists only to reproduce a pre-2026-12-22 "
        "number, and such a run is NOT comparable with the study's.",
    )
    ap.add_argument(
        "--reservoir_val_cache",
        type=str,
        default=None,
        help="Path to a held-out, transform-matched val npz (sequences, oracle_labels) "
        "for a non-genomic reservoir strategy — produced by applying the SAME transform "
        "to chr19/21/X backgrounds (scripts/generate_reservoir_cache.py --background_cache "
        "chr_val_ref_only.npz). Takes precedence over --chr_val; subsampled to val_frac*D "
        "so val stays ~proportional to the train size.",
    )
    ap.add_argument(
        "--early_stop_patience",
        type=int,
        default=None,
        help="Override early stopping patience (default 15). "
        "Use lower (e.g. 5) for fair-budget fixed-cost scaling runs.",
    )
    ap.add_argument(
        "--min_delta",
        type=float,
        default=1e-3,
        help="Minimum val-metric improvement to reset the patience timer (default 1e-3). "
        "Filters noise-level wiggles so early stopping triggers on true plateaus.",
    )
    ap.add_argument(
        "--parallel_gpus",
        type=int,
        default=1,
        help="Number of GPUs to use for per-round parallel training. With N>1, each "
        "round dispatches up to N configs simultaneously via subprocess.Popen "
        "workers (CUDA_VISIBLE_DEVICES set per worker). The SLURM job must "
        "allocate at least --parallel_gpus GPUs. Default 1 = legacy sequential.",
    )
    args = ap.parse_args()

    # Ray Tune scheduler engines (ray_asha/ray_bohb) own the whole trial loop, so
    # they cannot share a process with the round-based suggest/update strategies.
    # Require a Ray strategy to be the sole strategy for its out_dir.
    from experiments.ray_tune_search import RAY_STRATEGIES, run_ray_tune_search

    requested = [s.strip() for s in args.strategies.split(",") if s.strip()]
    ray_requested = [s for s in requested if s in RAY_STRATEGIES]
    if ray_requested:
        if len(requested) > 1:
            raise SystemExit(
                f"Ray scheduler strategies own the search loop and must be run alone "
                f"(one per out_dir). Got --strategies={args.strategies}."
            )
        run_ray_tune_search(args, ray_requested[0])
        return

    run_search(args)


if __name__ == "__main__":
    main()
