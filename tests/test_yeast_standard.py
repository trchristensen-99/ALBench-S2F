"""The yeast input standard, asserted rather than trusted.

Two things can drift silently and would be expensive to find later:

1. ``albench/yeast/standard.py`` restates the plasmid-flank literals that ``data/yeast.py``
   verified against the raw DREAM file. Two copies of a constant is how the repo ended up
   with a pair of 5'/3' literals in ``experiments/exp1_1_scaling.py`` that matched 0.00% of
   real rows at both ends. The copy exists so ``albench/`` does not import from ``data/``;
   this test is the price of the copy.

2. ``albench/yeast/encoding.py`` reimplements ``data/yeast.py``'s per-row normalisation in a
   vectorised form, because the original would not finish at 1M rows. "Vectorised" must not
   quietly mean "different", so the two are compared row for row on the awkward cases:
   rows with the embedded flank, rows without it, rows shorter and longer than 80 bp, and
   rows containing an N.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from albench.yeast import encoding, standard  # noqa: E402


def test_flank_literals_match_data_yeast():
    from data.yeast import YEAST_FLANK_3, YEAST_FLANK_5, YeastDataset

    assert standard.WIDE_FLANK_5 == YEAST_FLANK_5
    assert standard.WIDE_FLANK_3 == YEAST_FLANK_3
    assert standard.FLANK_5 == YeastDataset.FLANK_5_PRIME
    assert standard.FLANK_3 == YeastDataset.FLANK_3_PRIME
    assert standard.VARIABLE_LEN == YeastDataset.RANDOM_REGION_LENGTH
    assert standard.INPUT_LEN == YeastDataset.SEQUENCE_LENGTH == 150
    # The row prefix is what every raw DREAM / de Boer row actually starts with.
    assert standard.ROW_PREFIX == "TGCATTTTTTTCACATC"
    assert standard.ROW_SUFFIX == "GGTTACGGCTGTT"


def _rows():
    rng = np.random.default_rng(0)
    core = ["".join(rng.choice(list("ACGT"), 80)) for _ in range(16)]
    rows = [standard.ROW_PREFIX + c + standard.ROW_SUFFIX for c in core]  # the normal case
    rows += core  # already bare
    rows += [standard.ROW_PREFIX + c[:73] + standard.ROW_SUFFIX for c in core[:4]]  # short
    rows += [standard.ROW_PREFIX + c + "ACGTACGT" + standard.ROW_SUFFIX for c in core[:4]]  # long
    rows += [standard.ROW_PREFIX + "N" + c[1:] + standard.ROW_SUFFIX for c in core[:4]]  # ambiguous
    return rows


def test_dream_window_matches_data_yeast():
    from data.yeast import YeastDataset

    rows = _rows()
    ds = YeastDataset.__new__(YeastDataset)
    reference = list(YeastDataset._add_plasmid_context(ds, np.array(rows, dtype=object)))
    assert encoding.dream_window(rows) == reference
    assert all(len(s) == standard.INPUT_LEN for s in reference)


def test_onehot_matches_the_oracle_encoder():
    """4 channels equal the oracle's first four; 6 channels equal it exactly."""
    from data.utils import one_hot_encode

    rows = _rows()
    windows = encoding.dream_window(rows)
    want = np.stack([one_hot_encode(s, add_singleton_channel=False) for s in windows])
    got4 = encoding.onehot(rows, 4)
    assert got4.shape == (len(rows), 4, 150)
    np.testing.assert_array_equal(got4, want)
    got6 = encoding.onehot(rows, 6)
    assert got6.shape == (len(rows), 6, 150)
    np.testing.assert_array_equal(got6[:, :4], want)
    # The oracle sets both flag channels to zero at inference; so do we.
    assert got6[:, 4:].sum() == 0.0


def test_an_already_windowed_row_passes_through_unchanged():
    """The yeast pools store 150 bp windows; the raw-row path would quietly mangle them.

    Without the explicit case, the 3' strip fires (the window ends with FLANK_3), the 5'
    strip does not (it starts with FLANK_5, not ROW_PREFIX), and the crop keeps 57 bases of
    plasmid plus 23 of the variable region -- a model that trains fine on 71% constant input.
    """
    rows = _rows()[:8]
    windows = encoding.dream_window(rows)
    assert encoding.dream_window(windows) == windows
    np.testing.assert_array_equal(encoding.onehot(windows), encoding.onehot(rows))
    # and the mangling is what would happen without it
    naive = windows[0][: -len(standard.FLANK_3)][: standard.VARIABLE_LEN]
    assert naive != encoding.variable_region([windows[0]])[0]


def test_ambiguous_base_is_an_all_zero_column():
    x = encoding.onehot([standard.ROW_PREFIX + "N" * 80 + standard.ROW_SUFFIX])
    var = x[0, :, len(standard.FLANK_5) : len(standard.FLANK_5) + 80]
    assert var.sum() == 0.0


def test_reverse_complement_is_an_involution_and_leaves_flags_alone():
    rows = _rows()[:8]
    x = encoding.onehot(rows, 6)
    x[:, 5, :] = 1.0  # a non-zero singleton flag, to see whether it gets scrambled
    rc = encoding.reverse_complement(x)
    np.testing.assert_array_equal(encoding.reverse_complement(rc), x)
    assert rc[:, 5, :].min() == 1.0
    # A -> T at the mirrored position.
    np.testing.assert_array_equal(rc[:, 3, ::-1], x[:, 0, :])


@pytest.mark.parametrize("n", [1, 7])
def test_empty_and_tiny_batches(n):
    assert encoding.onehot([]).shape == (0, 4, 150)
    assert encoding.onehot(_rows()[:n]).shape == (n, 4, 150)
