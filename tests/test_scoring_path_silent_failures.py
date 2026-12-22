"""Regression tests for the scoring path's silent failures.

Every assertion here corresponds to a measured defect, not to a style preference. The class
they belong to is "the number came back plausible and wrong": a scorer that answers 0.0 for a
perfect prediction, or a readout that drops a member it cannot name, both look exactly like a
real negative result and neither leaves a trace.
"""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import numpy as np
import pytest

from albench.ensemble.menu import pearson

REPO = Path(__file__).resolve().parents[1]


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------- menu.pearson
def test_pearson_scores_a_perfect_prediction_as_one_despite_a_nan_label():
    """A single NaN used to make the centred sums NaN, so ``d > 0`` was False and a PERFECT
    prediction scored 0.0 -- indistinguishable from a member that learnt nothing."""
    y = np.arange(500.0)
    for n_nan in (1, 5, 50):
        lab = y.copy()
        lab[:n_nan] = np.nan
        assert pearson(y, lab) == pytest.approx(1.0), f"{n_nan} NaN labels"
        assert pearson(lab, y) == pytest.approx(1.0), f"{n_nan} NaN predictions"


def test_pearson_is_nan_not_zero_when_nothing_is_left_to_score():
    y = np.arange(500.0)
    lab = np.full(500, np.nan)
    assert np.isnan(pearson(y, lab))


def test_pearson_still_refuses_the_shapes_that_scored_as_zero():
    y = np.arange(500.0)
    with pytest.raises(ValueError):
        pearson(np.c_[y, -y], y)  # (N, 2) against (N,) -> broadcast outer product
    with pytest.raises(ValueError):
        pearson(y, y[:-1])  # length mismatch
    assert pearson(y.reshape(-1, 1), y) == pytest.approx(1.0)  # a column vector is fine


def test_pearson_keeps_zero_for_a_genuinely_constant_array():
    """0.0 is the defined answer for no variance; only the NaN path was wrong."""
    assert pearson(np.ones(500), np.arange(500.0)) == 0.0


# ------------------------------------------------------------------- rx190 readout parsing
RO = _load(REPO / "scripts/analysis/rx190_readout_dec22.py", "_rx190_readout")
MAN = _load(REPO / "scripts/analysis/rx190_manifest_dec22.py", "_rx190_manifest")


def _manifest_tags() -> list[str]:
    return [c["tag"] for c in MAN.cells()] + [f"base_none_rep{r}" for r in MAN.REPS]


def test_every_manifest_tag_parses_back_to_the_reservoir_and_rule_it_came_from():
    """`coverage_random` was once split as reservoir `<res>_coverage` + rule `random`, filing a
    coverage arm inside the control it is compared against. Round-tripping every tag the
    manifest can emit is what keeps the two tables in step."""
    for tag in _manifest_tags():
        m = RO.ARM_RE.match(f"rx190_{tag}")
        assert m is not None, f"ARM_RE does not match rx190_{tag}"
        res, rule, rep = m.group(1), m.group(2), int(m.group(3))
        assert f"{res}_{rule}_rep{rep}" == tag, f"rx190_{tag} misfiled as {res}/{rule}/rep{rep}"


def test_every_manifest_selection_filename_parses():
    for c in MAN.cells():
        name = f"sel_rx190_{c['tag']}_n100000.npz"
        m = RO.SEL_RE.match(name)
        assert m is not None, f"SEL_RE does not match {name}"
        assert f"{m.group(1)}_{m.group(2)}_rep{m.group(3)}" == c["tag"]


def test_the_rule_alternation_is_longest_first_so_a_two_word_rule_wins():
    """Built from run_al.METHODS; a short hand-kept copy dropped four live methods."""
    rules = re.search(r"\(none\|([^)]*)\)", RO.ARM_RE.pattern).group(1).split("|")
    lens = [len(r) for r in rules]
    assert lens == sorted(lens, reverse=True), "alternation is not longest-first"
    for rule in ("coverage_random", "unc_then_diverse", "badge_epistemic_only", "batchbald"):
        m = RO.ARM_RE.match(f"rx190_union6_{rule}_rep2")
        assert m and (m.group(1), m.group(2)) == ("union6", rule), rule


def test_an_unnamed_member_is_counted_rather_than_dropped_without_trace(tmp_path, capsys):
    """The way an arm goes missing is that its launcher loses `--tag`; the trainer then names
    the file `mc180_<cfg>_s<seed>`, which has no rx190_ prefix. Filtering the counter on that
    prefix made the one case that matters the one case with no trace."""
    src = (REPO / "scripts/analysis/rx190_readout_dec22.py").read_text()
    assert 'if name.startswith("rx190_"):' not in src, (
        "the unparsed counter is filtering on the rx190_ prefix again; a member named "
        "mc180_e300_wd05_s190001 would be dropped from both the table and the run-health block"
    )
    assert not RO.ARM_RE.match("mc180_e300_wd05_s190001")


# ------------------------------------------------------------- MCB blocking / balance
def test_mcb_verdict_depends_on_the_block_being_complete():
    """Why the readout must block on (reservoir, replicate) and not on replicate alone.

    Here `b` beats `a` by 0.01 in every cell the two share. Collapsing to the replicate
    index and averaging whatever ran lets `b` carry an extra, easier reservoir into one
    replicate, and the gap -- and the best set -- change without any strategy changing."""
    mcb = RO.load_mcb()
    cell = {  # (reservoir, rep) -> score, b is uniformly 0.010 better
        ("hard", 1): 0.50,
        ("hard", 2): 0.52,
        ("hard", 3): 0.51,
        ("easy", 1): 0.90,
        ("easy", 2): 0.91,
        ("easy", 3): 0.92,
    }
    a_cells = {k: v for k, v in cell.items()}  # `a` ran everywhere
    b_cells = {k: v + 0.010 for k, v in cell.items()}
    del a_cells[("easy", 3)]  # `a` has not finished that cell

    def by_rep(d):
        out = {}
        for (_res, rep), v in d.items():
            out.setdefault(rep, []).append(v)
        return {r: float(np.mean(v)) for r, v in out.items()}

    naive = mcb({"a": by_rep(a_cells), "b": by_rep(b_cells)}, 0.05)
    blocked = mcb({"a": a_cells, "b": b_cells}, 0.05)

    assert blocked["intervals"]["b"]["gap_to_best_other"] == pytest.approx(0.010, abs=1e-9), (
        "blocked on (reservoir, replicate) the gap must be the true 0.010"
    )
    assert naive["intervals"]["b"]["gap_to_best_other"] > 0.05, (
        "the unbalanced average should inflate the gap far past the truth"
    )
    assert len(blocked["replicates"]) == 5, "incomplete blocks must be dropped, not averaged"
    assert naive["df"] < blocked["df"], "blocking properly also buys degrees of freedom"


def test_the_readout_blocks_the_mcb_on_the_factors_it_is_not_comparing():
    src = (REPO / "scripts/analysis/rx190_readout_dec22.py").read_text()
    assert "block_of" in src and '"rule": lambda res, rule, rep: (res, rep)' in src, (
        "the rule-level MCB is collapsing to the replicate index again; with a partly "
        "finished grid each rule then averages a different set of reservoirs, and reservoir "
        "is the larger lever"
    )
    assert "incomplete block(s) DROPPED" in src, "dropped blocks must be named, not silent"


# ------------------------------------------------------------------------------ the stack
def test_the_stack_refuses_nan_rather_than_weighting_around_it():
    from albench.ensemble.stack import fit_elasticnet_stack

    rng = np.random.default_rng(0)
    y = rng.normal(size=600)
    X = np.stack([y + rng.normal(scale=0.5, size=600) for _ in range(4)])
    bad = X.copy()
    bad[2, 7] = np.nan
    with pytest.raises(ValueError):
        fit_elasticnet_stack(bad, y, X)


def test_the_unscaled_stack_collapses_onto_an_off_scale_member():
    """Documents the measured behaviour `fit_zscored_stack` exists to avoid: one member on a
    different output scale takes all the weight and zeroes the rest. Any caller that blends
    HETEROGENEOUS architectures must z-score first."""
    from albench.ensemble.stack import fit_elasticnet_stack, fit_zscored_stack

    rng = np.random.default_rng(0)
    y = rng.normal(size=2000)
    X = np.stack([y + rng.normal(scale=0.5, size=2000) for _ in range(4)])
    X[2] = X[2] * 1000.0 + 500.0
    _, _, info = fit_elasticnet_stack(X, y, X, return_info=True)
    assert info["n_kept"] == 1, "behaviour changed; re-check which stack the ensemblers call"
    assert int(np.sum(fit_zscored_stack(X, y).coef > 0)) > 1, "z-scored stack must keep several"
