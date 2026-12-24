"""The two-condition yeast path: shapes, stamps, and the contrast endpoint.

These are the checks that would have caught the bug this module was written for. The
documented yeast architecture-search command paired a (600000,) single-condition corpus with
a (20000,) single-condition validation set while the study's target is the two-column
glucose/glycerol pair, so the search optimised single-condition models and could not select
on the contrast objective at all. Nothing crashed, and nothing in the output said so.

So: a corpus and a validation set that disagree on column count must be refused BY NAME, a
multi-condition r must never be a ravelled one, and the contrast endpoint must be the
absolute recovered variance rather than a ratio.
"""

from __future__ import annotations

import numpy as np
import pytest

from albench.core.contrast import contrast_metrics
from albench.yeast.data import (
    PANEL_CONDITION_COLUMN,
    YeastLabelSpaceError,
    load_corpus,
    load_validation,
    n_label_cols,
)
from albench.yeast.harness import _col, pearson
from albench.yeast.standard import (
    CONDITIONS,
    N_CONDITIONS,
    YEAST_LABEL_IDS,
    YEAST_TWO_CONDITION_LABEL_IDS,
)

WINDOW = "A" * 150


def _write(path, n, cols, label_id, seed=0, task="yeast"):
    rng = np.random.default_rng(seed)
    seqs = np.array(
        ["".join(rng.choice(list("ACGT"), 150)) for _ in range(n)],
        dtype=object,
    )
    y = rng.normal(size=(n, cols)).astype(np.float32)
    np.savez_compressed(
        path,
        sequences=seqs,
        oracle_labels=y[:, 0] if cols == 1 else y,
        label_id=label_id,
        oracle_id=label_id,
        task=task,
        source="synthetic",
    )
    return [str(s) for s in seqs], y


# --- stamps -----------------------------------------------------------------------------


def test_the_deboer_stamp_is_a_known_yeast_label_space():
    # The pair corpora were stamped `dream_measured` -- Zenodo 10633252, a different
    # experiment on a different library. Correcting the stamp only helps if the loaders
    # accept the corrected one.
    assert "deboer_measured" in YEAST_LABEL_IDS
    assert "dream_measured" in YEAST_LABEL_IDS
    assert YEAST_TWO_CONDITION_LABEL_IDS == {"deboer_measured"}


def test_a_dream_stamp_on_a_two_column_corpus_is_still_loadable_but_distinguishable():
    # Both stamps are legal label spaces; what the stamp buys is being able to tell which
    # experiment a corpus came from, which the column count alone does not say.
    assert "dream_measured" not in YEAST_TWO_CONDITION_LABEL_IDS


# --- column counts ----------------------------------------------------------------------


def test_n_label_cols_treats_an_n_by_1_array_as_one_condition():
    assert n_label_cols(np.zeros(5)) == 1
    assert n_label_cols(np.zeros((5, 1))) == 1
    assert n_label_cols(np.zeros((5, 2))) == 2


def test_two_condition_corpus_keeps_both_columns(tmp_path):
    p = tmp_path / "pair_d10.npz"
    _write(p, 10, 2, "deboer_measured")
    seqs, y, meta = load_corpus(p)
    assert y.shape == (10, 2)
    assert meta["n_label_cols"] == N_CONDITIONS
    assert meta["conditions"] == list(CONDITIONS)
    assert meta["label_id"] == "deboer_measured"
    assert "de Boer" in meta["label_provenance"]


def test_single_condition_validation_is_refused_for_a_two_condition_corpus(tmp_path):
    corpus = tmp_path / "pair_d10.npz"
    val = tmp_path / "val_single.npz"
    _write(corpus, 10, 2, "deboer_measured", seed=1)
    _write(val, 8, 1, "dream_measured", seed=2)
    with pytest.raises(YeastLabelSpaceError) as e:
        load_validation(val, n_cols=2)
    msg = str(e.value)
    # The failure that cost a week named only the validation set's SIZE. Both column counts
    # and the asset to use instead have to be in the message.
    assert "2 label column" in msg and "has 1" in msg
    assert "yeast_pair_val_cache" in msg


def test_two_condition_validation_is_refused_for_a_single_condition_corpus(tmp_path):
    corpus = tmp_path / "random_d10.npz"
    val = tmp_path / "val_pair.npz"
    _write(corpus, 10, 1, "dream_measured", seed=3)
    _write(val, 8, 2, "deboer_measured", seed=4)
    with pytest.raises(YeastLabelSpaceError) as e:
        load_validation(val, n_cols=1)
    assert "yeast_val_cache" in str(e.value)


def test_a_matching_pair_loads(tmp_path):
    corpus = tmp_path / "pair_d10.npz"
    val = tmp_path / "val_pair.npz"
    _write(corpus, 10, 2, "deboer_measured", seed=5)
    _write(val, 8, 2, "deboer_measured", seed=6)
    tr_s, _, c = load_corpus(corpus)
    _, vy, v = load_validation(val, train_seqs=tr_s, n_cols=c["n_label_cols"])
    assert vy.shape == (8, 2)
    assert v["n_label_cols"] == 2


def test_a_human_pool_is_still_refused_by_name(tmp_path):
    p = tmp_path / "human.npz"
    _write(p, 4, 1, "oracle_v3", task="k562")
    with pytest.raises(YeastLabelSpaceError) as e:
        load_corpus(p)
    assert "HUMAN K562 oracle" in str(e.value)


# --- the multi-condition r ---------------------------------------------------------------


def test_pearson_over_two_conditions_is_the_per_column_mean_not_a_ravel():
    rng = np.random.default_rng(0)
    y = rng.normal(size=(200, 2))
    # Column 1 shifted far away: a ravelled correlation would be dominated by the offset
    # between the columns and would report a number near 1 for a useless model.
    y[:, 1] += 100.0
    pred = y + rng.normal(scale=0.5, size=y.shape)
    want = np.mean([np.corrcoef(pred[:, j], y[:, j])[0, 1] for j in range(2)])
    assert pearson(pred, y) == pytest.approx(want, abs=1e-12)
    flat = np.corrcoef(pred.ravel(), y.ravel())[0, 1]
    assert abs(flat - want) > 0.01  # the ravelled number really is a different number


def test_pearson_refuses_a_two_column_prediction_against_one_column_labels():
    # This is the eval-panel case: the panel is measured in one condition. Ravelling here
    # scores a two-condition model against one condition's labels and reports a plausible
    # number for it, so the caller has to select the column in the open.
    with pytest.raises(ValueError, match="multi-condition"):
        pearson(np.zeros((10, 2)), np.zeros(10))


def test_col_selects_the_panel_condition():
    v = np.arange(20, dtype=float).reshape(10, 2)
    assert np.array_equal(_col(v, PANEL_CONDITION_COLUMN), v[:, 0])
    assert np.array_equal(_col(np.arange(10.0), PANEL_CONDITION_COLUMN), np.arange(10.0))


# --- the contrast endpoint ----------------------------------------------------------------


def test_contrast_recovered_is_absolute_not_a_ratio():
    """A pair with 10x the difference variance and the same r must score 10x.

    This is the whole reason glucose/glycerol was chosen over complex/defined: r 0.776 and
    1.433 recoverable, against r 0.978 and 0.248. A normalised score picks the pair whose
    differences are smallest.
    """
    rng = np.random.default_rng(1)
    base = rng.normal(size=(2000, 2))
    noise = rng.normal(scale=0.4, size=base.shape)
    small = contrast_metrics(base + noise, base)
    big = contrast_metrics((base + noise) * np.sqrt(10.0), base * np.sqrt(10.0))
    assert big["r_diff"] == pytest.approx(small["r_diff"], abs=1e-9)
    assert big["var_diff"] == pytest.approx(10 * small["var_diff"], rel=1e-9)
    assert big["recovered"] == pytest.approx(10 * small["recovered"], rel=1e-9)
    assert small["recovered"] == pytest.approx(small["r2_from_corr"] * small["var_diff"], rel=1e-12)


def test_contrast_catches_a_head_that_ranks_right_and_scales_wrong():
    """The yl151 failure: positive r on the difference, negative variance explained.

    r2_from_corr cannot see it, because a correlation is scale-free. r2_explained can, and
    the calibration slope says by how much.
    """
    rng = np.random.default_rng(2)
    true = rng.normal(size=(2000, 2))
    d = true[:, 0] - true[:, 1]
    # A prediction whose difference is a tenth of the true difference: perfectly ranked,
    # badly scaled -- the difference head that never left its initialisation.
    pred = np.stack([0.05 * d, -0.05 * d], axis=1)
    c = contrast_metrics(pred, true)
    assert c["r_diff"] > 0.99
    assert c["r2_from_corr"] > 0.98
    assert c["r2_explained"] < 0.5
    assert c["slope"] == pytest.approx(10.0, rel=0.05)


def test_contrast_refuses_a_single_condition_array():
    with pytest.raises(ValueError):
        contrast_metrics(np.zeros(10), np.zeros(10))
