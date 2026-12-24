"""Yeast (S. cerevisiae random-promoter MPRA) half of the benchmark.

Everything a yeast student needs that the human code cannot supply unchanged lives here:
the input standard (:mod:`albench.yeast.standard`), the encoder
(:mod:`albench.yeast.encoding`), the corpus/validation/eval-panel loaders
(:mod:`albench.yeast.data`) and the student harness (:mod:`albench.yeast.harness`).

The human half is K562-shaped from end to end -- a 200 bp insert in human plasmid, a
chromosome holdout, the V0c validation asset and 18 K562 eval sets. None of that is wrong
for yeast so much as *inapplicable*, and the failure mode when it is applied anyway is
silence: human loaders accept yeast sequences and return plausible numbers. So this package
exists to make the yeast path explicit, and the arch loop's ``--task`` flag exists to make
choosing the wrong one impossible rather than merely unlikely.
"""

from __future__ import annotations

from albench.yeast.standard import (
    CHANNELS,
    FLANK_3,
    FLANK_5,
    INPUT_LEN,
    SHIFT_MAX,
    VARIABLE_LEN,
)

__all__ = [
    "CHANNELS",
    "FLANK_3",
    "FLANK_5",
    "INPUT_LEN",
    "SHIFT_MAX",
    "VARIABLE_LEN",
]
