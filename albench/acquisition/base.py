"""Acquisition function interfaces."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from albench.model import SequenceModel


class AcquisitionFunction(ABC):
    """Base interface for active learning acquisition functions."""

    @abstractmethod
    def select(
        self,
        student: SequenceModel,
        candidates: list[str],
        n_select: int,
    ) -> np.ndarray:
        """Select indices from candidates."""


def posterior_samples(student: SequenceModel, candidates: list[str], n_mc: int = 30) -> np.ndarray:
    """``(T, N)`` posterior samples for the candidates: ensemble members first, MC dropout last.

    ONE resolver, because duck-typing this at each call site is what broke it. Every
    rule that needs a posterior -- BatchBALD and both binned rules -- asks here, so a
    student that exposes its members under a name one call site does not know about
    cannot degrade for that rule alone while working for the others.

    The failure this exists to stop was silent and expensive. ``BatchBALDAcquisition``
    required BOTH ``models`` and ``_predict_member``; the study's acquisition student
    (``acquisition.legnet_bank.LegNetBank``) has ``models`` but spells the second one
    ``_member_predictions``, so the check fell through to the MC-dropout branch. That
    branch calls ``predict()`` n_mc times on an ensemble that is in ``eval()`` with no
    dropout, so all T samples are IDENTICAL, the epistemic variance is exactly zero and
    every pick is arbitrary. The acq41 runs show what that cost: ``n_informative_`` 0 of
    10,000, a selected label mean of 0.470 against a pool mean of 0.469 (i.e. random,
    while epistemic reached 1.989), and 18,404 s of GPU to produce it.

    So: resolve the members by any of the names a student in this repo uses, and if we
    do end up sampling and the samples do not move, RAISE. A zero-variance posterior is
    not a weak signal to be ranked, it is the absence of one, and the previous warning
    was emitted and ignored for three full arms.
    """
    seqs = list(candidates)
    out: np.ndarray | None = None

    # A bank that computes all members in one pass (acquisition.legnet_bank.LegNetBank).
    fn = getattr(student, "member_predictions", None) or getattr(
        student, "_member_predictions", None
    )
    if callable(fn):
        out = np.asarray(fn(seqs), dtype=float)
    else:
        models = getattr(student, "models", None)
        per_member = getattr(student, "_predict_member", None)
        if models is not None and callable(per_member):
            # One member at a time (ensemble.menu.MenuEnsemble).
            out = np.stack([np.asarray(per_member(m, seqs), dtype=float) for m in models], axis=0)

    if out is None:
        # MC dropout, which assumes the student leaves dropout active at predict time.
        out = np.stack(
            [np.asarray(student.predict(seqs), dtype=float) for _ in range(n_mc)], axis=0
        )

    if out.ndim != 2 or out.shape[1] != len(seqs):
        raise ValueError(
            f"posterior samples must be (T, N={len(seqs)}); got {out.shape}. A "
            "multi-output student has to be reduced to one scalar per sequence first "
            "(see LegNetBank.head) -- ravelling it here would score T*k values as if "
            "they were candidates."
        )
    if out.shape[0] < 2 or np.allclose(out, out[0]):
        raise ValueError(
            f"the {out.shape[0]} posterior samples are identical, so epistemic "
            "uncertainty is exactly zero and every selection would be arbitrary. The "
            "student is deterministic: give it an ensemble with >1 distinct member, or "
            "a student that keeps dropout active in predict(). Selecting anyway would "
            "return a full, plausible-looking batch that is in fact random."
        )
    return out
