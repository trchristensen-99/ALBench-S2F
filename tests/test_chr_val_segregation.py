"""Validation is held out by CHROMOSOME, and a random carve out of the pool is refused.

The defect: ``load_chr_train_pool(chr_val=False)`` -- the DEFAULT, taken by the HP search
and by Ray Tune -- carved 10% of the training pool at random and called it validation.
Two things were wrong with it at once, and these tests pin both.

*The holdout.* Validation came from the training chromosomes, so a model was selected on
chromosomes it had trained on. chr7/chr13 are test and chr19/21/X validation, and the
holdout is absolute (AGENTS.md).

*The nesting.* The subsample above it is a permutation PREFIX, so D=10k is a subset of
D=30k by construction -- and then the carve re-permuted over ``len(seqs) == D`` and split
the same prefix in a different place. Measured on ``genomic_d300000.npz`` at seed 0: only
8,129 of the 9,000 D=10k training rows are still training rows at D=30k, the two
validation sets share 126 of 1,000, and 874 of the 1,000 D=10k VALIDATION rows are D=30k
TRAINING rows. ``test_unsafe_carve_reproduces_the_measured_leak`` reproduces that
arithmetic on a synthetic pool so the number cannot be quietly re-introduced.
"""

from __future__ import annotations

import numpy as np
import pytest

from albench.core.holdouts import (
    HELD_OUT_CHROMS,
    TEST_CHROMS,
    VAL_CHROMS,
    assert_no_heldout_chroms,
    overlap,
)

shs = pytest.importorskip("experiments.scaling_hp_search")


def _pool(path, n, prefix="TRAIN"):
    rng = np.random.default_rng(0)
    np.savez(
        path,
        sequences=np.asarray([f"{prefix}{i:07d}" for i in range(n)], dtype=object),
        oracle_labels=rng.normal(size=n).astype(np.float32),
        oracle_id="oracle_v3",
        strategy="genomic",
        seed=np.int64(42),
    )
    return path


@pytest.fixture
def chr_val_cache(tmp_path, monkeypatch):
    """A stand-in for outputs/chr_split_cache/chr_val_ref_only.npz (the real chr19/21/X)."""
    cache = tmp_path / "chr_split_cache"
    cache.mkdir()
    n = 500
    np.savez(
        cache / "chr_val_ref_only.npz",
        sequences=np.asarray([f"CHRVAL{i:05d}" for i in range(n)], dtype=object),
        oracle_labels=np.random.default_rng(1).normal(size=n).astype(np.float32),
        real_labels=np.zeros(n, np.float32),
    )
    monkeypatch.setattr(shs, "CACHE", cache)
    return cache


# --- the holdout constants ------------------------------------------------------------


def test_holdout_constants_are_the_five_chromosomes():
    assert TEST_CHROMS == ("chr7", "chr13")
    assert VAL_CHROMS == ("chr19", "chr21", "chrX")
    assert set(HELD_OUT_CHROMS) == {"chr7", "chr13", "chr19", "chr21", "chrX"}


@pytest.mark.parametrize("bad", ["chr7", "chr13", "chr19", "chr21", "chrX"])
def test_assert_no_heldout_chroms_refuses_every_held_out_chromosome(bad):
    with pytest.raises(RuntimeError, match="held-out chromosomes"):
        assert_no_heldout_chroms(["chr1", "chr2", bad], "sampler under test")


def test_assert_no_heldout_chroms_allows_an_explicit_exemption():
    """A loader building the VALIDATION set is the one caller allowed to hold chr19."""
    assert_no_heldout_chroms(["chr19", "chr21"], "the val loader", allow=VAL_CHROMS)
    with pytest.raises(RuntimeError):  # ...but still not a test chromosome
        assert_no_heldout_chroms(["chr19", "chr7"], "the val loader", allow=VAL_CHROMS)


def test_overlap_finds_a_shared_sequence():
    n, shared = overlap(["a", "b", "c"], ["c", "d"])
    assert (n, shared) == (1, {"c"})


# --- the loader -----------------------------------------------------------------------


def test_chromosome_held_out_validation_is_the_default():
    import inspect

    sig = inspect.signature(shs.load_chr_train_pool)
    assert sig.parameters["chr_val"].default is True
    assert sig.parameters["unsafe_random_val_carve"].default is False


def test_random_val_carve_is_refused(tmp_path, chr_val_cache):
    pool = _pool(tmp_path / "genomic_d1000.npz", 1000)
    with pytest.raises(SystemExit) as ei:
        shs.load_chr_train_pool(D=None, reservoir_cache=pool, chr_val=False)
    msg = str(ei.value)
    assert "not chromosome-segregated" in msg and "not nested" in msg
    assert "unsafe_random_val_carve" in msg, "the refusal must name its own escape hatch"


def test_chr_val_keeps_the_whole_prefix_and_nests_across_D(tmp_path, chr_val_cache):
    """The property the pools exist to support: a bigger D only ADDS training rows."""
    pool = _pool(tmp_path / "genomic_d3000.npz", 3000)
    tr_small, _, va_small, _ = shs.load_chr_train_pool(D=1000, reservoir_cache=pool)
    tr_big, _, va_big, _ = shs.load_chr_train_pool(D=3000, reservoir_cache=pool)
    assert len(tr_small) == 1000 and len(tr_big) == 3000, "no rows lost to a val carve"
    assert set(tr_small) <= set(tr_big), "D=1000 is not contained in D=3000"
    assert va_small == va_big, "the validation set must not move with D"
    assert not (set(tr_big) & set(va_big)), "train and val share a sequence"


def test_unsafe_carve_reproduces_the_measured_leak(tmp_path, chr_val_cache):
    """The flagged path still does the wrong thing -- that is what makes it reproducible.

    Same arithmetic as the measurement on genomic_d300000: the D=10k validation rows
    become D=30k training rows, and the training prefix is no longer nested.
    """
    pool = _pool(tmp_path / "genomic_d30000.npz", 30_000)
    kw = dict(reservoir_cache=pool, chr_val=False, unsafe_random_val_carve=True)
    tr_s, _, va_s, _ = shs.load_chr_train_pool(D=10_000, **kw)
    tr_b, _, va_b, _ = shs.load_chr_train_pool(D=30_000, **kw)
    assert len(tr_s) == 9_000 and len(va_s) == 1_000
    leaked = set(va_s) & set(tr_b)
    assert leaked, "the unsafe path is supposed to leak; the reproduction is wrong"
    assert not set(tr_s) <= set(tr_b), "and it is supposed to break nesting"
    # Roughly 90% of the smaller val set lands in the larger training set, as measured.
    assert 0.8 < len(leaked) / len(va_s) <= 1.0


def test_train_val_overlap_is_refused(tmp_path, chr_val_cache, monkeypatch):
    """A reservoir that regenerated a validation sequence must fail, not score well on it.

    This is the zoonomia failure mode seen by its EFFECT: the sampler's own chromosome
    filter can be correct-looking and still emit a sequence that is in chr19/21/X.
    """
    z = np.load(chr_val_cache / "chr_val_ref_only.npz", allow_pickle=True)
    leaked = [str(s) for s in z["sequences"][:5]]
    seqs = leaked + [f"TRAIN{i:07d}" for i in range(995)]
    np.savez(
        tmp_path / "genomic_d1000.npz",
        sequences=np.asarray(seqs, dtype=object),
        oracle_labels=np.zeros(len(seqs), np.float32),
        oracle_id="oracle_v3",
        strategy="genomic",
        seed=np.int64(42),
    )
    with pytest.raises(SystemExit, match="ALSO in the\ntraining set|ALSO in the"):
        shs.load_chr_train_pool(D=None, reservoir_cache=tmp_path / "genomic_d1000.npz")

    monkeypatch.setenv("HP_ALLOW_TRAIN_VAL_OVERLAP", "5")  # on the record, not silent
    tr, _, va, _ = shs.load_chr_train_pool(D=None, reservoir_cache=tmp_path / "genomic_d1000.npz")
    assert len(set(tr) & set(va)) == 5


def test_val_protocol_stamp_distinguishes_the_two_paths():
    """A directory cannot mix numbers from the broken path with chromosome-held-out ones."""

    class A:
        epochs = 10
        reservoir_val_cache = None
        chr_val = True
        unsafe_random_val_carve = False

    prov = {"oracle_id": "oracle_v3", "test_set_version": "v1"}
    safe = shs.build_regime(A(), 15, 1e-3, prov)
    A.unsafe_random_val_carve = True
    unsafe = shs.build_regime(A(), 15, 1e-3, prov)
    assert safe["val_protocol"] == "chr_val"
    assert unsafe["val_protocol"] == "per_combo_10pct"
    assert shs.regime_key(safe) != shs.regime_key(unsafe)
