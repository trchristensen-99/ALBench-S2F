"""Multi-condition (``--n_out`` > 1) shape contracts for the architecture loop.

Every failure pinned here was silent or near-silent in production. The n_out=2 cells trained
zero models for days because the training pool had two label columns and the chr19/21/X
validation set had one: the training step succeeded, and the mismatch surfaced one
validation pass later as ``size of tensor a (2) must match the size of tensor b (29449)``,
which reads as a bug in the proposed model rather than in the data. The other half of the
hazard is quieter still -- correlating a two-column prediction against one column's labels
returns a plausible number, so a model that was only ever scored on K562 would be reported
as a cell-type-specificity result.
"""

from __future__ import annotations

import numpy as np
import pytest

from albench.arch_search.arch_autoresearch import pear
from albench.arch_search.validate import build_and_check
from experiments.scaling_hp_search import label_columns


class _Z:
    """The subset of an npz's interface that ``label_columns`` uses."""

    def __init__(self, **cols):
        self._c = cols
        self.files = list(cols)

    def __getitem__(self, k):
        return self._c[k]


def test_pear_averages_columns_and_is_not_a_flattened_correlation():
    rng = np.random.default_rng(0)
    y = rng.normal(size=(500, 2))
    # Column 1 is offset far from column 0: flattening would centre both on one global mean
    # and report a correlation driven by the offset rather than by either column.
    y[:, 1] += 50.0
    p = y + rng.normal(scale=0.3, size=y.shape)
    both = pear(p, y)
    per_col = [pear(p[:, j], y[:, j]) for j in range(2)]
    assert both == pytest.approx(float(np.mean(per_col)), abs=1e-9)
    assert pear(p.ravel(), y.ravel()) > both + 0.01  # flattening flatters, by the offset


def test_pear_refuses_to_score_two_columns_against_one():
    """The silent-wrong case: (N,2) predictions, (N,) labels. It must not return a number."""
    rng = np.random.default_rng(1)
    y = rng.normal(size=600)
    p = np.stack([y + rng.normal(scale=0.2, size=600), rng.normal(size=600)], 1)
    with pytest.raises(ValueError, match="multi-condition"):
        pear(p, y)
    # Selecting the column explicitly is the supported way to say "K562 only".
    assert pear(p[:, 0], y) > 0.9


def test_label_columns_stacks_the_k562_column_first():
    n = 32
    z = _Z(
        sequences=np.arange(n),
        oracle_labels=np.zeros(n, np.float32),
        hepg2_label=np.ones(n, np.float32),
    )
    labels, cols = label_columns(z, "pool.npz")
    assert cols == ["oracle_labels", "hepg2_label"]
    assert labels.shape == (n, 2)
    assert labels[:, 0].max() == 0.0 and labels[:, 1].min() == 1.0


def test_both_conditions_come_from_the_same_labelling_pass(capsys):
    """oracle_labels on chr19/21/X is the in-sample ensemble; hepg2_label beside it is
    out-of-fold. Mixing routings is invisible per column and lands in their difference."""
    rng = np.random.default_rng(3)
    n = 400
    oof = rng.normal(size=n).astype(np.float32)
    z = _Z(
        sequences=np.arange(n),
        oracle_labels=(oof + 0.2 * rng.normal(size=n)).astype(np.float32),  # legacy, ensemble
        k562_label=oof,  # same pass as hepg2 below
        hepg2_label=(oof - 0.5).astype(np.float32),
    )
    labels, cols = label_columns(z, "chr_val.multicell.npz")
    assert cols == ["k562_label", "hepg2_label"]
    assert np.array_equal(labels[:, 0], oof)
    # and the swap is announced, with the agreement measured rather than assumed
    assert "using k562_label" in capsys.readouterr().out


def test_label_columns_single_condition_stays_1d():
    n = 16
    z = _Z(sequences=np.arange(n), oracle_labels=np.zeros(n, np.float32))
    labels, cols = label_columns(z, "pool.npz")
    assert cols == ["oracle_labels"] and labels.ndim == 1


def test_label_columns_matches_k562_label_to_oracle_labels():
    """A val set relabelled by label_pool_multicell.py keys K562 as `k562_label`; a pool
    labelled earlier keys the same quantity `oracle_labels`. They are one condition."""
    n = 8
    z = _Z(
        sequences=np.arange(n),
        k562_label=np.zeros(n, np.float32),
        hepg2_label=np.ones(n, np.float32),
    )
    labels, cols = label_columns(z, "val.npz", want=["oracle_labels", "hepg2_label"])
    assert cols == ["k562_label", "hepg2_label"]
    assert labels.shape == (n, 2)


def test_label_columns_refuses_a_val_set_missing_a_condition():
    """What the n2 cells actually hit: a K562-only validation set under a 2-column pool."""
    n = 8
    z = _Z(sequences=np.arange(n), oracle_labels=np.zeros(n, np.float32))
    with pytest.raises(SystemExit, match="hepg2_label"):
        label_columns(z, "chr_val_ref_only.npz", want=["oracle_labels", "hepg2_label"])


def test_build_and_check_requires_two_columns_when_n_out_is_two():
    torch = pytest.importorskip("torch")
    assert torch  # the import is the point; the sources below are run by build_and_check

    one_col = (
        "import torch.nn as nn\n"
        "class Model(nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.c = nn.Conv1d(4, 8, 3, padding=1)\n"
        "        self.h = nn.Linear(8, 1)\n"
        "    def forward(self, x):\n"
        "        return self.h(self.c(x).mean(-1)).squeeze(-1)\n"
    )
    two_col = one_col.replace("nn.Linear(8, 1)", "nn.Linear(8, 2)").replace(".squeeze(-1)", "")
    # A single-column model under n_out=2 is the failure the proposer is warned about; it
    # must be rejected before it is given a GPU, not after 20 minutes of training.
    m, v = build_and_check(one_col, seq_len=240, n_out=2)
    assert m is None and "shape" in v.reason
    m, v = build_and_check(two_col, seq_len=240, n_out=2)
    assert m is not None, v.reason
    # And the single-condition contract is unchanged: (batch,), not (batch,1).
    m, v = build_and_check(one_col, seq_len=240, n_out=1)
    assert m is not None, v.reason
