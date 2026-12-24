"""Turn raw yeast rows into the standard student input, vectorised.

``data/yeast.py`` does the same normalisation one sequence at a time, inside a Python loop
that also builds a 150-character string per row and then one-hots it character by character.
That is fine for the 20,000-row validation split it was written for and is about 40x too slow
for the 600k-6M corpora the yeast plan is organised around -- the repo's standing rule is that
a per-sequence Python loop which is fine at n=1,000 will not finish at n=1,000,000.

Here the per-row work is three string slices, and everything after that is numpy on one flat
byte buffer. ``tests/test_yeast_encoding.py`` asserts the result is identical, row for row, to
what ``data/yeast.py`` produces, so "vectorised" cannot quietly mean "different".
"""

from __future__ import annotations

import numpy as np

from albench.yeast.standard import (
    CHANNELS,
    FLANK_3,
    FLANK_5,
    INPUT_LEN,
    ROW_PREFIX,
    ROW_SUFFIX,
    VARIABLE_LEN,
)

# code 0..3 = ACGT, 4 = anything else (encoded as an all-zero column, as the oracle does)
_LUT = np.full(256, 4, np.uint8)
for _i, _c in enumerate("ACGT"):
    _LUT[ord(_c)] = _i
    _LUT[ord(_c.lower())] = _i


def _flank_codes(s: str) -> np.ndarray:
    return _LUT[np.frombuffer(s.encode("ascii"), np.uint8)]


_F5 = _flank_codes(FLANK_5)
_F3 = _flank_codes(FLANK_3)


def variable_region(seqs) -> list[str]:
    """The 80 bp variable region of each row, with any embedded flank stripped.

    Mirrors ``data.yeast.YeastDataset._add_plasmid_context`` exactly for a RAW row, including
    the order of the two strips (3' first) and the pad-right/crop-right behaviour for rows
    whose random region is not exactly 80 bp -- about 20% of the de Boer condition rows are
    107-109 bp rather than 110, so this is the common case, not an edge case.

    It also accepts a row that is ALREADY the 150 bp window, which ``data/yeast.py`` does not.
    The yeast pools in ``outputs/grid_pools/yeast_raw/`` store exactly that (median length
    150; the motif pools store bare 80-mers, so both forms are already in use). Running the
    raw-row path over a 150 bp window is the quiet kind of wrong: the window ends with
    ``FLANK_3`` so the 3' strip fires, it does not start with ``ROW_PREFIX`` so the 5' strip
    does not, and the crop then keeps the first 80 bases -- which is 57 bases of plasmid flank
    and the first 23 bases of the variable region. The model trains, the loss falls, and 71%
    of every input is the same constant.
    """
    out = []
    for s in seqs:
        s = str(s).upper()
        if len(s) == INPUT_LEN and s.startswith(FLANK_5) and s.endswith(FLANK_3):
            out.append(s[len(FLANK_5) : len(FLANK_5) + VARIABLE_LEN])
            continue
        if s.endswith(ROW_SUFFIX):
            s = s[: -len(ROW_SUFFIX)]
        if s.startswith(ROW_PREFIX):
            s = s[len(ROW_PREFIX) :]
        if len(s) < VARIABLE_LEN:
            s = s + "N" * (VARIABLE_LEN - len(s))
        elif len(s) > VARIABLE_LEN:
            s = s[:VARIABLE_LEN]
        out.append(s)
    return out


def dream_window(seqs) -> list[str]:
    """Each row as the 150 bp string the oracle was trained on."""
    return [FLANK_5 + v + FLANK_3 for v in variable_region(seqs)]


def codes(seqs) -> np.ndarray:
    """(N, 150) uint8 of 0..3 for ACGT and 4 for everything else."""
    var = variable_region(seqs)
    n = len(var)
    buf = bytearray(n * VARIABLE_LEN)
    for i, v in enumerate(var):
        buf[i * VARIABLE_LEN : (i + 1) * VARIABLE_LEN] = v.encode("ascii", "replace")
    mid = _LUT[np.frombuffer(bytes(buf), np.uint8)].reshape(n, VARIABLE_LEN)
    return np.concatenate(
        [np.broadcast_to(_F5, (n, len(_F5))), mid, np.broadcast_to(_F3, (n, len(_F3)))], axis=1
    )


def onehot(seqs, channels: int = CHANNELS, singleton=None) -> np.ndarray:
    """(N, channels, 150) float32, ACGT channel order.

    ``channels=6`` appends the oracle's reverse-complement and singleton flags. The RC flag is
    always zero -- that is what the oracle does at inference, and a student that sees a
    constant channel learns nothing from it. ``singleton`` fills the sixth channel when given;
    it is label-derived, so passing it for anything that will be evaluated leaks.
    """
    if channels not in (4, 6):
        raise ValueError(f"channels must be 4 or 6, got {channels}")
    c = codes(seqs)
    n = c.shape[0]
    X = np.zeros((n, channels, INPUT_LEN), np.float32)
    rows, cols = np.nonzero(c < 4)
    X[rows, c[rows, cols], cols] = 1.0
    if channels == 6 and singleton is not None:
        X[:, 5, :] = np.asarray(singleton, np.float32)[:, None]
    return X


def reverse_complement(X: np.ndarray) -> np.ndarray:
    """Reverse-complement a batch encoded by :func:`onehot`.

    Only the four base channels are flipped. Flipping all six would turn the oracle's flag
    channels into position-dependent noise, which is the kind of change that costs 0.03 r and
    leaves nothing in the output saying why.
    """
    out = X[..., ::-1].copy()
    out[:, :4, :] = out[:, :4, :][:, ::-1, :]
    return out
