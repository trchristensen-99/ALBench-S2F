"""The posterior any batch rule selects on must actually move, and the members must be found.

Pins the acq41 failure: ``BatchBALDAcquisition`` duck-typed on ``models`` AND
``_predict_member``, but the study's acquisition student
(``albench.acquisition.legnet_bank.LegNetBank``) names that method
``_member_predictions``. The check fell through to the MC-dropout branch, which calls
``predict()`` thirty times on a deterministic eval-mode ensemble, so every sample was
identical, the epistemic variance was exactly zero and the whole 10,000-sequence batch
was arbitrary. It did not raise and it did not look wrong: the recorded evidence is
``n_informative_`` = 0 of 10,000 and a selected label mean of 0.470 against a pool mean
of 0.469 (random), after 18,404 s of GPU.

So two things are pinned here: the resolver finds the members under BOTH spellings, and
a posterior that does not move is a hard error rather than a full, plausible batch.
"""

from __future__ import annotations

import numpy as np
import pytest

from albench.acquisition.base import posterior_samples
from albench.acquisition.batchbald import BatchBALDAcquisition

N = 60
M = 8
RNG = np.random.default_rng(0)
MEMBERS = RNG.normal(size=(M, N))
CANDS = [f"S{i}" for i in range(N)]


class BulkBank:
    """A bank that returns every member in one pass -- LegNetBank's shape."""

    def __init__(self) -> None:
        self.models = list(range(M))

    def _member_predictions(self, seqs):
        return MEMBERS[:, : len(seqs)]

    def predict(self, seqs):
        return MEMBERS[:, : len(seqs)].mean(0)


class PerMemberBank:
    """A bank queried one member at a time -- MenuEnsemble's shape."""

    def __init__(self) -> None:
        self.models = list(range(M))

    def _predict_member(self, m, seqs):
        return MEMBERS[m, : len(seqs)]

    def predict(self, seqs):
        return MEMBERS[:, : len(seqs)].mean(0)


class DeterministicStudent:
    """Has ``models`` but no member accessor the rules know -- the broken case.

    Before the fix this silently became thirty copies of one prediction.
    """

    def __init__(self) -> None:
        self.models = list(range(M))

    def predict(self, seqs):
        return MEMBERS[:, : len(seqs)].mean(0)


class MultiOutputBank:
    """Emits two values per sequence without reducing them to a scalar."""

    def _member_predictions(self, seqs):
        return RNG.normal(size=(M, len(seqs), 2))


@pytest.mark.parametrize("cls", [BulkBank, PerMemberBank])
def test_members_are_found_under_either_spelling(cls):
    s = posterior_samples(cls(), CANDS, n_mc=30)
    assert s.shape == (M, N)
    np.testing.assert_allclose(s, MEMBERS)


def test_deterministic_student_raises_instead_of_selecting_at_random():
    with pytest.raises(ValueError, match="identical"):
        posterior_samples(DeterministicStudent(), CANDS, n_mc=30)


def test_batchbald_refuses_a_deterministic_student():
    """The whole point: the rule must not return a plausible batch here."""
    with pytest.raises(ValueError, match="identical"):
        BatchBALDAcquisition(n_mc_samples=30, seed=0).select(DeterministicStudent(), CANDS, 10)


def test_batchbald_on_a_real_ensemble_is_informative_and_not_random():
    acq = BatchBALDAcquisition(seed=0)
    idx = acq.select(BulkBank(), CANDS, 10)
    assert len(set(idx.tolist())) == 10
    # Rank <= M-1, so at least a few picks must be objective-driven -- 0 is the symptom.
    assert acq.n_informative_ > 0
    assert acq.n_informative_ <= M - 1
    # And the first pick is the highest-variance candidate, not candidate 0 by default.
    assert idx[0] == int(np.argmax(MEMBERS.var(axis=0)))


def test_multi_output_is_refused_rather_than_ravelled():
    with pytest.raises(ValueError, match=r"\(T, N"):
        posterior_samples(MultiOutputBank(), CANDS, n_mc=4)


def test_coverage_profile_accounts_for_every_selected_sequence():
    """``realised_per_stratum_`` is the claim "this corpus covers the range", so it has
    to describe the batch that was actually selected.

    It used to record only the FIRST fill pass. When strata are uneven -- ties in
    predicted activity collapse a quantile edge -- most of the batch comes from the
    second, redistributing pass, and those picks were not counted: a 600-sequence batch
    reported 120 and printed zero for 8 of 10 strata, while 80% of it had in fact gone
    to the two strata that still had candidates.
    """
    from albench.acquisition.coverage import ActivityCoverageAcquisition

    rng = np.random.default_rng(0)
    act = np.concatenate([np.zeros(1800), rng.normal(5, 0.3, 200)])

    class Skewed:
        separates_uncertainty = True

        def predict(self, c):
            return act[: len(c)]

        def uncertainty(self, c):
            return rng.random(len(c))

    cands = [f"s{i}" for i in range(len(act))]
    for n in (600, 1500):
        acq = ActivityCoverageAcquisition(seed=0, n_strata=10)
        sel = acq.select(Skewed(), cands, n)
        assert len(set(sel.tolist())) == n
        assert sum(acq.realised_per_stratum_) == n
        assert acq.n_short_strata_ == 8  # the shortfall is still reported
