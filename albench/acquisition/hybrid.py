"""Uncertainty as a filter, diversity as the tie-break, in a chosen layer's geometry.

The two rules that work at all do different things. Uncertainty finds what the ensemble
disagrees about but says nothing about whether the batch repeats itself; farthest-point
spreads a batch out but is indifferent to whether any of it is informative. Measured
separately at the 30k start they land at 0.1633 and 0.1636 genomic MSE -- close enough that
neither dominates, which is the usual reason to try combining them.

The combination here is deliberately the simple one: keep the most uncertain
``oversample * n_select`` candidates, then run greedy farthest-point inside that shortlist.
Uncertainty decides WHAT is worth labelling and diversity decides WHICH of those to take, so
the batch cannot collapse onto one uncertain region. BADGE is the same idea on a fixed
embedding -- the last-layer gradient -- whereas this runs in whatever layer the caller picks,
which matters because the layer turned out to be worth more than the rule: farthest-point
scores 0.1636 at main.3 and 0.1820 at main.1 on the same pool and bank.

``oversample`` is the whole knob. At 1 the shortlist is the batch and this is plain
uncertainty; as it grows, diversity gets more say and uncertainty less, and at
``oversample >= len(candidates) / n_select`` it is plain farthest-point. Reporting it is not
optional: a hybrid quoted without its oversample is not a reproducible rule.
"""

from __future__ import annotations

import numpy as np

from albench.acquisition.base import AcquisitionFunction
from albench.model import SequenceModel


class UncertaintyThenDiversityAcquisition(AcquisitionFunction):
    """Shortlist by epistemic uncertainty, then farthest-point inside the shortlist."""

    def __init__(self, oversample: float = 4.0, seed: int | None = None) -> None:
        if oversample < 1:
            raise ValueError("oversample must be >= 1; below 1 the shortlist cannot fill the batch")
        self.oversample = float(oversample)
        self.seed = seed

    def select(
        self,
        student: SequenceModel,
        candidates: list[str],
        n_select: int,
    ) -> np.ndarray:
        if n_select > len(candidates):
            raise ValueError("n_select cannot exceed candidate count")
        if not student.separates_uncertainty:
            # A one-member bank reports zero spread for everything, which would silently
            # turn the shortlist into "the first k candidates" and this rule into
            # farthest-point on an arbitrary slice.
            raise RuntimeError(
                "this student cannot separate epistemic uncertainty; the shortlist would "
                "be arbitrary. Use a bank with at least two members."
            )

        u = np.asarray(student.epistemic_uncertainty(candidates), float)
        k = int(min(len(candidates), max(n_select, round(self.oversample * n_select))))
        # argpartition, not argsort: the shortlist is a set, its internal order is irrelevant
        # and sorting 10M candidates to take 600k of them is wasted work.
        short = np.argpartition(-u, k - 1)[:k]

        from albench.acquisition.diversity import DiversityAcquisition

        sub = [candidates[i] for i in short]
        picked = DiversityAcquisition(seed=self.seed).select(student, sub, n_select)
        return short[np.asarray(picked, int)]
