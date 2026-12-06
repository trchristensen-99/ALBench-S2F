"""Diversity-driven acquisition based on student embeddings."""

from __future__ import annotations

import numpy as np

from albench.acquisition.base import AcquisitionFunction
from albench.model import SequenceModel


class DiversityAcquisition(AcquisitionFunction):
    """Greedy farthest-point (LCMD) selection in embedding space.

    Maintains minimum distances incrementally for O(N*k) total cost
    instead of the naive O(N*k^2) approach.

    Parameters
    ----------
    seed : int | None
        RNG seed used to pick the first point.  When ``None``, the
        first point is always index 0 for backward compatibility.
    """

    def __init__(self, seed: int | None = None) -> None:
        self.seed = seed

    def select(
        self,
        student: SequenceModel,
        candidates: list[str],
        n_select: int,
    ) -> np.ndarray:
        """Select a diverse subset of candidate indices."""
        if n_select > len(candidates):
            raise ValueError("n_select cannot exceed candidate count")

        embeddings = student.embed(candidates)
        n = len(embeddings)

        # Pick first point
        if self.seed is not None:
            first = int(np.random.default_rng(self.seed).integers(n))
        else:
            first = 0

        return _farthest_point(np.ascontiguousarray(embeddings), n_select, first)


def _farthest_point(x: np.ndarray, k: int, first: int) -> np.ndarray:
    """Greedy farthest-point, on the GPU when there is one.

    The loop is O(N*k) either way; what decides whether it finishes is the constant.
    Expanding ``(points - centre) ** 2`` materialises an (N, d) temporary on every one of
    the k iterations -- at N=700,000 and k=150,000 that is terabytes of memory traffic
    through one core, and a real run sat at 99.7% CPU and 0% GPU for 47 hours without
    finishing. Expanding the square instead, |p|^2 - 2 p.c + |c|^2, turns each iteration
    into one matrix-vector product against a precomputed norm, which BLAS and CUDA both do
    at streaming speed with no temporary.
    """
    n = len(x)
    try:
        import torch
    except ImportError:  # pragma: no cover - torch is present wherever this runs for real
        torch = None

    if torch is not None and torch.cuda.is_available():
        dev = torch.device("cuda")
        t = torch.as_tensor(x, dtype=torch.float32, device=dev)
        sq = (t * t).sum(1)
        min_d = torch.full((n,), float("inf"), dtype=torch.float32, device=dev)
        sel = torch.empty(k, dtype=torch.long, device=dev)
        # Keep the cursor on the device: reading it back each step would force k host
        # synchronisations, which at k=150,000 costs more than the arithmetic.
        cur = torch.as_tensor(first, device=dev)
        for i in range(k):
            sel[i] = cur
            d = sq - 2.0 * (t @ t[cur]) + sq[cur]
            torch.minimum(min_d, d, out=min_d)
            min_d[cur] = float("-inf")
            cur = torch.argmax(min_d)
        return sel.cpu().numpy().astype(np.int64)

    sq = np.einsum("ij,ij->i", x, x)
    min_d = np.full(n, np.inf, dtype=x.dtype)
    sel = np.empty(k, dtype=np.int64)
    cur = first
    for i in range(k):
        sel[i] = cur
        d = sq - 2.0 * (x @ x[cur]) + sq[cur]
        np.minimum(min_d, d, out=min_d)
        min_d[cur] = -np.inf
        cur = int(np.argmax(min_d))
    return sel
