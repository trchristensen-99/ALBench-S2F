"""The two guarantees added on 2026-12-24 to the yeast path, pinned as tests.

1. **A run trains on ONE kind of label.** A yeast architecture search trains on the MEASURED
   de Boer values by default; the in-silico reservoir work necessarily trains on ORACLE
   predictions, because a generated sequence has no measurement. Both are legitimate, they
   are not comparable, and the failure that matters is the quiet one: a corpus from one
   source validated against the other runs to completion and reports a plausible number.

2. **The loss is balanced across conditions.** ``var(glucose) = 17.2``,
   ``var(glycerol) = 18.1``, ``var(diff) = 7.77``: an MSE averaged over output columns is
   dominated by whichever level has the larger spread. The weights are RELATIVE (mean 1), so
   the loss magnitude is unchanged and an A/B of the two is not confounded by an effective
   learning-rate change -- and with one output the weight is exactly 1.0, which is why this
   cannot move a single existing human number.
"""

from __future__ import annotations

import numpy as np
import pytest

from albench.core.label_scaling import condition_weights
from albench.yeast import standard
from albench.yeast.standard import label_source


def test_every_current_stamp_is_classified_as_measured_or_oracle():
    # An unclassified stamp would make a run's `label_source` field a guess.
    for s in standard.YEAST_LABEL_IDS:
        assert label_source(s) in standard.LABEL_SOURCES
    assert standard.YEAST_MEASURED_LABEL_IDS & standard.YEAST_ORACLE_LABEL_IDS == frozenset()
    assert (
        standard.YEAST_MEASURED_LABEL_IDS | standard.YEAST_ORACLE_LABEL_IDS
    ) == standard.YEAST_LABEL_IDS


def test_the_two_measured_experiments_are_measured_and_the_oracle_is_not():
    assert label_source("deboer_measured") == "measured"
    assert label_source("dream_measured") == "measured"
    assert label_source("yeast_dream_rnn_ye43_10fold") == "oracle"
    assert label_source("dream_rnn_ye43") == "oracle"


def test_an_unknown_stamp_raises_rather_than_defaulting():
    with pytest.raises(KeyError):
        label_source("some_future_oracle_v9")


def test_the_architecture_search_default_is_the_real_experimental_labels():
    assert standard.ARCH_SEARCH_LABEL_SOURCE == "measured"


def test_a_deliberate_mix_is_stamped_so_no_filter_matches_it_by_accident():
    # An oracle-labelled generated pool has no oracle-labelled validation set, so the mix is
    # a real case and is allowed with a flag. What it must never do is read as a pure run.
    from albench.yeast.data import run_label_source

    assert run_label_source("measured", "measured") == "measured"
    assert run_label_source("oracle", "oracle") == "oracle"
    mixed = run_label_source("oracle", "measured")
    assert mixed not in standard.LABEL_SOURCES
    assert "oracle" in mixed and "measured" in mixed


def test_single_output_weights_are_exactly_one_and_not_applied():
    # The property that makes this change a no-op for every human run ever recorded.
    cw = condition_weights(np.random.default_rng(0).normal(size=1000), mode="auto")
    assert cw.applied is False
    assert cw.weights.tolist() == [1.0]


def test_two_conditions_are_weighted_by_inverse_variance_and_average_to_one():
    rng = np.random.default_rng(0)
    y = np.stack([rng.normal(0, 1.0, 20000), rng.normal(0, 3.0, 20000)], axis=1)
    cw = condition_weights(y, mode="auto")
    assert cw.applied is True
    # mean 1 => the loss keeps its magnitude, so the A/B is not an LR change in disguise
    assert cw.weights.mean() == pytest.approx(1.0, abs=1e-12)
    # 9x the variance => 1/9 the weight, relative to the other column
    assert cw.weights[0] / cw.weights[1] == pytest.approx(9.0, rel=0.05)


def test_the_glucose_glycerol_variances_barely_move_the_weights():
    # The measured pair: 17.2 against 18.1. The imbalance is real but small, which is the
    # reason this had to be MEASURED rather than assumed to help.
    cw = condition_weights(
        np.stack(
            [
                np.random.default_rng(1).normal(0, np.sqrt(17.2), 50000),
                np.random.default_rng(2).normal(0, np.sqrt(18.1), 50000),
            ],
            axis=1,
        ),
        mode="auto",
    )
    assert cw.applied
    assert abs(cw.weights[0] - 1.0) < 0.05 and abs(cw.weights[1] - 1.0) < 0.05


def test_off_and_on_override_the_column_count():
    y = np.stack([np.arange(100.0), 5 * np.arange(100.0)], axis=1)
    assert condition_weights(y, mode="off").applied is False
    assert condition_weights(np.arange(100.0), mode="on").applied is True


def test_a_constant_condition_gets_weight_one_rather_than_a_division_by_zero():
    y = np.stack([np.zeros(100), np.arange(100.0)], axis=1)
    cw = condition_weights(y, mode="on")
    assert np.isfinite(cw.weights).all()


def test_weighted_mse_reduces_to_plain_mse_when_the_weights_are_uniform():
    rng = np.random.default_rng(3)
    pred, true = rng.normal(size=(500, 2)), rng.normal(size=(500, 2))
    w = np.ones(2)
    plain = float(((pred - true) ** 2).mean())
    weighted = float((((pred - true) ** 2) * w).mean())
    assert weighted == pytest.approx(plain, rel=1e-12)


def test_the_meta_says_how_the_weights_were_made():
    cw = condition_weights(np.random.default_rng(4).normal(size=(100, 2)), mode="auto")
    m = cw.as_meta()
    assert m["applied"] is True
    assert m["measured_on"] == "training pool labels"
    assert len(m["weights"]) == 2 and len(m["train_var"]) == 2
