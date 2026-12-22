"""The chromosome holdout, named once, plus the guards that MEASURE it.

WHY A MODULE FOR FIVE STRINGS. The holdout is stated in AGENTS.md -- chr7/chr13 test,
chr19/21/X validation -- and has been re-typed in at least seven places
(``albench/celltype/data.py``, ``albench/reservoir/encode_accessibility.py``,
``zoonomia_orthologs.py``, ``motif_planted_v2.py``, ``albench/core/registry.py``,
``albench/arch_search/cameo.py``, ``tests/test_holdout_defaults.py``). Every time it was
re-typed, one copy came out short: the ``zoonomia`` sampler drew 7.37% of its regions
from validation chromosomes while ``zoonomia_orthologs`` did not, and the
``mutagenesis base=zoonomia`` resolver read the raw sequence column of the same asset
and perturbed validation CREs. The constant is cheap; the divergence is not.

WHY THE GUARD IS A MEASUREMENT AND NOT A DEFAULT. Every one of those leaks got past a
correct-looking default. ``PhylogeneticZoonomiaSampler`` still defaults
``exclude_chroms`` to the validation trio alone on the stated grounds that "chr7 and
chr13 are already excluded upstream" -- an assumption about an asset file, checked
nowhere. :func:`assert_no_heldout_chroms` checks the data that actually came back, so a
rebuilt asset, a narrowed ``exclude_chroms=`` or a new reader cannot reintroduce the
same leak quietly. AGENTS.md: "verify with a measurement, not with 'it runs'".
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np

TEST_CHROMS: tuple[str, ...] = ("chr7", "chr13")
VAL_CHROMS: tuple[str, ...] = ("chr19", "chr21", "chrX")
HELD_OUT_CHROMS: tuple[str, ...] = TEST_CHROMS + VAL_CHROMS


def assert_no_heldout_chroms(chrom: Iterable, who: str, *, allow: Sequence[str] = ()) -> None:
    """Refuse a training set that contains any held-out chromosome.

    ``allow`` is for the one legitimate case -- a loader building the VALIDATION set,
    which is supposed to be chr19/21/X and nothing else -- and must be spelled out by
    the caller, so "this one is meant to contain chr19" is a statement in the source
    rather than an absent check.
    """
    arr = np.asarray(list(chrom), dtype=object).astype(str)
    banned = [c for c in HELD_OUT_CHROMS if c not in set(allow)]
    bad = np.isin(arr, np.array(banned, dtype=object).astype(str))
    if bad.any():
        counts = {c: int((arr == c).sum()) for c in banned if (arr == c).any()}
        raise RuntimeError(
            f"{who}: {int(bad.sum()):,} of {len(arr):,} sequences are on held-out "
            f"chromosomes {counts}. chr7/chr13 are the test holdout and chr19/21/X the "
            "validation holdout; nothing may train on them (AGENTS.md)."
        )


def overlap(train_seqs: Iterable[str], val_seqs: Iterable[str]) -> tuple[int, set[str]]:
    """How many training sequences also appear in the validation set, and which.

    The chromosome holdout is enforced on REGIONS, but several reservoirs emit the same
    200-mer from different starting regions (``zoonomia_orthologs`` pools are 15.4%
    exact duplicates internally), and a derived strategy can regenerate a validation
    sequence from a training one. Identity of the string is the only check that catches
    that, and it is the check that would have caught the zoonomia breach by its effect
    rather than by reading the sampler.
    """
    v = set(val_seqs)
    shared = {s for s in train_seqs if s in v}
    return len(shared), shared
