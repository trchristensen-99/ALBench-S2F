"""Two scoring paths that returned a plausible number for a shape they could not score.

``menu.pearson`` is the unmasked centred-sum form, so a mismatched shape BROADCASTS
instead of raising; and the rx190 readout parsed arm names with a hand-kept list of
acquisition rules that had fallen behind ``run_al.METHODS``.
"""

from __future__ import annotations

import numpy as np
import pytest


def test_pearson_refuses_shapes_it_would_otherwise_score_wrongly():
    """A column vector used to score ~0 however good the prediction was.

    ``menu.pearson`` is the unmasked centred-sum form, so ``a * b`` BROADCASTS: an
    (N, 1) prediction against (N,) labels became the (N, N) outer product and a perfect
    prediction came out at -1.8e-16, which reads as a broken student. The masked
    variants of the same helper elsewhere in the repo raise on that input; this one did
    not. (N, 2) against (N,) scored 0.500 where the per-column values were 0.98/0.12.
    """
    from albench.ensemble.menu import pearson

    y = np.random.default_rng(0).normal(size=100)
    assert pearson(y, y) == pytest.approx(1.0)
    assert pearson(y[:, None], y) == pytest.approx(1.0)  # was -1.8e-16
    assert pearson(y[None, :], y) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="one scalar per sequence"):
        pearson(np.stack([y, -y], axis=1), y)
    with pytest.raises(ValueError, match="predictions and"):
        pearson(np.concatenate([y, -y]), y)


def test_rx190_arm_names_parse_for_every_registered_method():
    """The readout's arm-name regex must cover run_al.METHODS, and not split greedily.

    The hand-kept alternation dropped the four methods added on 2026-11-24/25 with no
    counter, and `(.+)` greedy filed `coverage_random` as reservoir `<res>_coverage`
    with rule `random` -- i.e. inside the random control it is meant to be compared to.
    """
    import importlib.util
    import pathlib

    from albench.acquisition.run_al import METHODS

    p = pathlib.Path(__file__).resolve().parents[1] / "scripts/analysis/rx190_readout_dec22.py"
    spec = importlib.util.spec_from_file_location("rx190_readout", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    for rule in METHODS:
        m = mod.ARM_RE.match(f"rx190_motif_shared_core_{rule}_rep2")
        assert m, f"{rule} does not parse"
        assert (m.group(1), m.group(2), m.group(3)) == ("motif_shared_core", rule, "2")
    assert mod.ARM_RE.match("rx190_as10m_none_rep1").group(2) == "none"
