"""The fast farthest-point path must pick the same points as the obvious slow one.

The rewrite replaced an explicit ``(points - centre) ** 2`` with the expanded form
``|p|^2 - 2 p.c + |c|^2``, which is the same quantity only up to floating point. These
pin the selection itself rather than the timing, because a diversity selection that
silently drifts would still look like a plausible batch.
"""

from __future__ import annotations

import numpy as np

from albench.acquisition.diversity import _farthest_point


def _reference(x: np.ndarray, k: int, first: int) -> np.ndarray:
    """The pre-rewrite implementation, kept here as the thing to agree with."""
    min_dist = np.full(len(x), np.inf, dtype=np.float64)
    selected = [first]
    min_dist = np.minimum(min_dist, np.sum((x - x[first]) ** 2, axis=1))
    while len(selected) < k:
        min_dist[selected[-1]] = -np.inf
        best = int(np.argmax(min_dist))
        selected.append(best)
        min_dist = np.minimum(min_dist, np.sum((x - x[best]) ** 2, axis=1))
    return np.asarray(selected, dtype=np.int64)


def test_matches_the_naive_implementation():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(400, 16)).astype(np.float64)
    for k in (1, 2, 37, 200):
        got = _farthest_point(x, k, first=5)
        assert got.tolist() == _reference(x, k, first=5).tolist(), f"diverged at k={k}"


def test_duplicates_are_deferred_not_dropped():
    """zoonomia_orthologs pools are 15.4% exact duplicates, so this is a real input."""
    rng = np.random.default_rng(1)
    base = rng.normal(size=(50, 8))
    x = np.repeat(base, 2, axis=0)  # every point has an exact twin
    got = _farthest_point(x, 50, first=0)
    assert len(set(got.tolist())) == 50, "a point was selected twice"
    # A twin is at distance 0, so it must lose to every unvisited distinct point.
    picked_rows = {tuple(np.round(x[i], 9)) for i in got}
    assert len(picked_rows) == 50, "a duplicate was taken before the distinct points ran out"


def test_selects_the_extremes_first():
    """A property the distance identity must preserve: spread beats clustering."""
    x = np.concatenate(
        [np.zeros((30, 2)) + 0.001 * np.arange(30)[:, None], [[10.0, 0.0], [0.0, 10.0]]]
    )
    got = _farthest_point(x, 3, first=0)
    assert 30 in got.tolist() and 31 in got.tolist(), "the two far points were not chosen"
