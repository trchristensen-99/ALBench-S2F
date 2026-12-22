"""BADGE: Batch Active learning by Diverse Gradient Embeddings, for regression.

A LITERAL PORT OF BADGE IS SILENTLY BROKEN HERE. BADGE embeds each candidate as the
last-layer loss gradient under a hypothetical label. For a Gaussian regression head
with the model's own prediction as that label,

    dL/dw = -((y - mu) / sigma^2) * z(x)   and with y = mu this is exactly 0

for every candidate, so k-means++ runs on a set of identical zero vectors and returns
an arbitrary subset. The method degenerates to random selection and nothing in the
code or the output says so. The obvious repair -- sampling y ~ N(mu, sigma^2) -- is
worse than it looks: the gradient norm becomes proportional to ||z||/sigma, which
DECREASES with uncertainty.

What we do instead: take the expected gradient outer product rather than one sampled
gradient. For a Gaussian head that is the Fisher information z z^T / sigma^2, so the
natural embedding is z(x)/sigma(x). We then weight by EPISTEMIC over ALEATORIC
uncertainty:

    e(x) = ( sigma_epi(x) / sigma_ale(x) ) * z(x)

The ratio matters for MPRA specifically. Activity is estimated from read counts, so
weakly-expressed sequences carry large aleatoric variance; an acquisition function
driven by total uncertainty will spend its whole batch on sequences whose labels we
cannot measure precisely however many we order. The ratio declines to pay for noise
that will not shrink.

INTERPRETING A RESULT FROM THIS REQUIRES THE CONTROLS in this module:
``epistemic_only`` (uncertainty without diversity) and ``kmeanspp_only`` (diversity
without uncertainty), plus random. Without them, a gain cannot be attributed to the
fusion rather than to either half alone.
"""

from __future__ import annotations

import logging

import numpy as np

from albench.acquisition.base import AcquisitionFunction
from albench.model import SequenceModel

logger = logging.getLogger(__name__)


def kmeanspp(
    points: np.ndarray, k: int, rng: np.random.Generator, report: dict | None = None
) -> np.ndarray:
    """k-means++ seeding: pick k points, each far from those already chosen.

    ``report`` receives ``n_kmeanspp_`` and ``n_uniform_fallback_``. The collapse below
    used to be a log line only, and in this project a warning that is logged and not
    stamped gets emitted and ignored for whole arms: BatchBALD's did, for three.
    """
    n = len(points)
    if k > n:
        raise ValueError(f"cannot select {k} from {n} candidates")
    first = int(rng.integers(n))
    selected = [first]
    min_dist = np.sum((points - points[first]) ** 2, axis=1)
    while len(selected) < k:
        probs = min_dist.copy()
        probs[selected] = 0.0
        total = probs.sum()
        if total <= 0:
            # Every remaining point coincides with a centre. Falling back to uniform
            # keeps the batch full, but it means the embedding has collapsed -- which
            # is exactly the degeneracy this module exists to avoid, so say so.
            logger.warning(
                "k-means++ distances all zero after %d/%d picks: the embedding has "
                "collapsed and the rest of the batch is effectively random",
                len(selected),
                k,
            )
            mask = np.ones(n, dtype=bool)
            mask[selected] = False
            remaining = np.where(mask)[0]
            take = min(k - len(selected), remaining.size)
            if report is not None:
                report["n_kmeanspp_"] = len(selected)
                report["n_uniform_fallback_"] = int(take)
            selected.extend(rng.choice(remaining, size=take, replace=False).tolist())
            break
        idx = int(rng.choice(n, p=probs / total))
        selected.append(idx)
        np.minimum(min_dist, np.sum((points - points[idx]) ** 2, axis=1), out=min_dist)
    if report is not None:
        report.setdefault("n_kmeanspp_", min(k, len(selected)))
        report.setdefault("n_uniform_fallback_", 0)
    return np.asarray(selected[:k], dtype=np.int64)


class BADGEAcquisition(AcquisitionFunction):
    """Uncertainty-weighted embeddings seeded by k-means++.

    Args:
        seed: Random seed.
        mode: ``"ratio"`` uses sigma_epi/sigma_ale (the default and the intended
            method); ``"epistemic"`` uses sigma_epi alone, which is the
            uncertainty-without-diversity behaviour when combined with a top-k
            selector; ``"total"`` reproduces the naive total-uncertainty scaling for
            comparison.
        eps: Floor on the aleatoric term, so a near-zero denominator cannot make one
            candidate dominate the embedding.
    """

    def __init__(self, seed: int | None = None, mode: str = "ratio", eps: float = 1e-3) -> None:
        if mode not in ("ratio", "epistemic", "total"):
            raise ValueError(f"mode must be ratio/epistemic/total, got {mode!r}")
        self.seed = seed
        self.mode = mode
        self.eps = eps

    def _weights(self, student: SequenceModel, candidates: list[str]) -> np.ndarray:
        if self.mode == "total":
            return np.asarray(student.uncertainty(candidates), dtype=float)
        epi = np.asarray(student.epistemic_uncertainty(candidates), dtype=float)
        if self.mode == "epistemic":
            return epi
        if not getattr(student, "separates_uncertainty", False):
            logger.warning(
                "%s cannot separate epistemic from aleatoric uncertainty, so "
                "mode='ratio' reduces to total-uncertainty weighting. Use an ensemble "
                "or MC-dropout student, or pass mode='total' deliberately.",
                type(student).__name__,
            )
            return epi
        ale = np.asarray(student.aleatoric_uncertainty(candidates), dtype=float)
        # A CONSTANT denominator is not a ratio: dividing by it rescales every weight by
        # the same number, which k-means++ is invariant to, so mode='ratio' is then
        # exactly mode='epistemic'. That is the live case, not a hypothetical --
        # LegNetBank.aleatoric_uncertainty() returns ones, because students here are
        # trained on oracle PREDICTIONS and those carry no replicate-derived error term.
        # The whole epistemic/aleatoric argument in this module's docstring is therefore
        # inert in every run made so far, and a result reported as "BADGE's fusion" is
        # really BADGE weighted by epistemic uncertainty alone. Say so where it happens.
        if ale.size and float(np.nanstd(ale)) <= 0.0:
            logger.warning(
                "%s reports a CONSTANT aleatoric uncertainty (%.3g), so the "
                "epistemic/aleatoric ratio is a rescaling and mode='ratio' is "
                "identical to mode='epistemic'. Report it as epistemic weighting, not "
                "as a fusion.",
                type(student).__name__,
                float(ale.flat[0]),
            )
        return epi / np.maximum(ale, self.eps)

    def select(
        self,
        student: SequenceModel,
        candidates: list[str],
        n_select: int,
    ) -> np.ndarray:
        if n_select > len(candidates):
            raise ValueError("n_select cannot exceed candidate count")
        z = np.asarray(student.embed(candidates), dtype=float)
        w = self._weights(student, candidates)
        if z.ndim != 2 or len(z) != len(candidates):
            raise ValueError(f"embed() must return (N, D); got {z.shape}")
        emb = z * w[:, None]
        # The weight IS the rule's per-candidate score; k-means++ then trades some of it
        # for coverage. Stamping it lets a run say how much of the batch the uncertainty
        # term actually drove -- which is the difference between BADGE and k-means++ on a
        # collapsed embedding, and that difference is invisible in the batch itself.
        self.scores_ = np.asarray(w, dtype=float)
        emb = np.asarray(emb, dtype=float)
        spread = float(np.linalg.norm(emb, axis=1).std())
        # Effective dimension of the embedding k-means++ measures distance in. The
        # penultimate layer -- the default -- carries ~1.1 of them on this bank and
        # recovers the model's own prediction at R^2 1.000, so a "diversity" selection
        # there is a re-ranking by predicted activity. That is a documented property of
        # the layer, not of BADGE, and it has to travel with the result.
        c = emb - emb.mean(0)
        sv = np.linalg.svd(c, compute_uv=False) ** 2
        self.effective_dim_ = float(sv.sum() ** 2 / max((sv**2).sum(), 1e-300))
        logger.info(
            "BADGE embedding: D=%d, effective dimension %.2f, weight sd %.4g",
            emb.shape[1],
            self.effective_dim_,
            float(np.std(w)),
        )
        if spread < 1e-12:
            raise ValueError(
                "BADGE embeddings have no spread -- every candidate maps to the same "
                "point, so selection would be random. This is the degeneracy described "
                "in the module docstring; check that uncertainty() is not constant."
            )
        rep: dict = {}
        out = kmeanspp(emb, n_select, np.random.default_rng(self.seed), report=rep)
        self.n_kmeanspp_, self.n_uniform_fallback_ = rep["n_kmeanspp_"], rep["n_uniform_fallback_"]
        return out


class EpistemicOnlyAcquisition(AcquisitionFunction):
    """CONTROL: top-k by epistemic uncertainty. Uncertainty without diversity."""

    def __init__(self, seed: int | None = None) -> None:
        self.seed = seed

    def select(self, student: SequenceModel, candidates: list[str], n_select: int) -> np.ndarray:
        if n_select > len(candidates):
            raise ValueError("n_select cannot exceed candidate count")
        u = np.asarray(student.epistemic_uncertainty(candidates), dtype=float)
        self.scores_ = u
        return np.argsort(-u)[:n_select].astype(np.int64)


class KMeansPPOnlyAcquisition(AcquisitionFunction):
    """CONTROL: k-means++ on raw embeddings. Diversity without uncertainty."""

    def __init__(self, seed: int | None = None) -> None:
        self.seed = seed

    def select(self, student: SequenceModel, candidates: list[str], n_select: int) -> np.ndarray:
        if n_select > len(candidates):
            raise ValueError("n_select cannot exceed candidate count")
        z = np.asarray(student.embed(candidates), dtype=float)
        rep: dict = {}
        out = kmeanspp(z, n_select, np.random.default_rng(self.seed), report=rep)
        self.n_kmeanspp_, self.n_uniform_fallback_ = rep["n_kmeanspp_"], rep["n_uniform_fallback_"]
        return out
