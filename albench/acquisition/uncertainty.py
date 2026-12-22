"""Uncertainty acquisition function."""

from __future__ import annotations

import numpy as np

from albench.acquisition.base import AcquisitionFunction
from albench.model import SequenceModel


class UncertaintyAcquisition(AcquisitionFunction):
    """Select candidates with the largest uncertainty scores."""

    def select(
        self,
        student: SequenceModel,
        candidates: list[str],
        n_select: int,
    ) -> np.ndarray:
        """Rank by uncertainty and return top-k indices."""
        if n_select > len(candidates):
            raise ValueError("n_select cannot exceed candidate count")
        scores = student.uncertainty(candidates)
        # Kept so the caller can stamp the realised separation between what was taken and
        # what was passed over. A rule that has silently collapsed to random still returns
        # a full, plausible batch; it cannot also fake a score that separates the two.
        self.scores_ = np.asarray(scores, dtype=float)
        return np.argsort(scores)[-n_select:]
