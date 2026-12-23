"""Regressions for the Dec-22 pilot scripts (rx190/rx191/rx192).

Each test is one silent failure that produced a full, plausible artefact. They are grouped
here rather than per script because the scripts are launcher-driven analysis code with no
importable entry point; what is tested is the function or the arithmetic that failed.
"""

from __future__ import annotations

import importlib.util
import os
import re

import numpy as np
import pytest

ANALYSIS = os.path.join(os.path.dirname(__file__), "..", "scripts", "analysis")


def _load(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ANALYSIS, path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- rx191 ensemble assembly


def test_elasticnet_panel_matrix_must_carry_every_fitted_column():
    """The blend is applied to the candidates it was FITTED on, not to the kept ones.

    ``fit_elasticnet_stack`` fits on (n_models, n_points).T, so ``enet.coef_`` has one entry
    per CANDIDATE. The panel loop used to stack only the chosen members, and sklearn refuses
    a different feature count outright -- so every run in which the fit dropped a candidate
    (the normal case: dropping is how membership is decided) died after the table printed and
    before any artefact was written.
    """
    from albench.ensemble.stack import fit_elasticnet_stack

    rng = np.random.default_rng(0)
    n, k = 1500, 6
    y = rng.normal(size=n)
    val = np.stack(
        [y + rng.normal(0, 0.5, n) for _ in range(3)] + [rng.normal(0, 1, n) for _ in range(3)]
    )
    test = np.stack([rng.normal(0, 1, n) for _ in range(k)])
    _, _, _, enet = fit_elasticnet_stack(val, y, test, return_info=True, return_estimator=True)
    kept = [i for i in range(k) if abs(enet.coef_[i]) > 0]
    assert 0 < len(kept) < k, "the fixture must drop at least one candidate to be a test"

    with pytest.raises(ValueError):
        enet.predict(np.stack([test[i] for i in kept]).T)  # the old, kept-only matrix

    # The full matrix is accepted, and the dropped columns contribute nothing to it.
    full = enet.predict(test.T)
    scrambled = test.copy()
    for i in range(k):
        if i not in kept:
            scrambled[i] = rng.normal(0, 100, n)
    assert np.allclose(full, enet.predict(scrambled.T))


# ------------------------------------------------------------------- rx192 shard arithmetic


@pytest.mark.parametrize("n_total", [10_000_000, 60_000_001, 27, 28, 29])
@pytest.mark.parametrize("n_shards", [1, 7, 28])
def test_shard_ranges_cover_the_pool_exactly_once(n_total: int, n_shards: int):
    """No gap, no overlap, and the union is the whole pool."""
    prev_hi, total = 0, 0
    for s in range(n_shards):
        lo = n_total * s // n_shards
        hi = n_total * (s + 1) // n_shards
        assert lo == prev_hi, f"shard {s} starts at {lo}, previous ended at {prev_hi}"
        prev_hi, total = hi, total + (hi - lo)
    assert prev_hi == n_total and total == n_total


def test_out_of_range_shard_is_refused_not_silently_empty():
    """``n`` is arithmetic, so an out-of-range shard asks for rows that are not there.

    The launcher derives the shard index from SLURM_ARRAY_TASK_ID with no bound of its own,
    so an array sized to anything but members x shards reaches this.
    """
    src = open(os.path.join(ANALYSIS, "rx192_score_pool_dec22.py")).read()
    assert "is outside 0.." in src, "rx192 must refuse --shard outside the grid"
    assert "but got" in src, "rx192 must check the slice length against the arithmetic range"

    n_total, n_shards, shard = 60_000_000, 28, 28
    lo = n_total * shard // n_shards
    hi = n_total * (shard + 1) // n_shards
    assert len(np.arange(n_total)[lo:hi]) == 0 and hi - lo > 0, (
        "the arithmetic row count disagrees with the empty slice; that is what the guard is for"
    )


def test_mig_launcher_refuses_an_array_that_is_not_members_times_shards():
    sb = open(os.path.join(ANALYSIS, "rx190_launch", "rx192_score_mig.sbatch")).read()
    assert "SLURM_ARRAY_TASK_COUNT" in sb and "WANT=" in sb, (
        "the MIG launcher must refuse an array size that drops or over-runs shards"
    )


def test_shards_must_share_the_basis_and_the_layer_it_was_fitted_on():
    """A missing basis is a missing dependency, not a licence to fit a private one.

    Two shards see different rows of an unshuffled pool, so the probe can rank near-tied
    layers differently; a Conv1d, its BatchNorm and its activation all emit the same channel
    count, so projecting one through the other's basis succeeds and returns coordinates that
    are quietly wrong.
    """
    src = open(os.path.join(ANALYSIS, "rx192_score_pool_dec22.py")).read()
    assert "does not exist. Run the --fit_basis_only pass" in src, (
        "a --basis that is absent must raise, not fall through to a per-shard basis"
    )
    assert 'basis_layer = str(b["layer"])' in src, "the basis's stamped layer must be read back"
    assert "layer, layer_source = basis_layer" in src, (
        "the shard must hook the layer the basis was fitted on"
    )
    assert "if a.basis and Path(a.basis).exists():" not in src, (
        "the silent exists() fallback must be gone"
    )


def test_layer_ranking_breaks_ties_on_depth_not_on_the_layer_name():
    """``tried.sort(reverse=True)`` compared whole tuples, so an exact tie was broken by name."""
    cand = [("main.1", None), ("main.2", None), ("main.3", None)]
    order = {nm: i for i, (nm, _) in enumerate(cand)}
    tried = [(5.0, "main.1", ()), (5.0, "main.3", ()), (4.0, "main.2", ())]

    old = sorted(tried, reverse=True)
    assert old[0][1] == "main.3", "the old sort picked the alphabetically-last tied layer"

    new = sorted(tried, key=lambda t: (-t[0], order[t[1]]))
    assert new[0][1] == "main.1", "ties must resolve to the shallower (first-probed) layer"


# ---------------------------------------------------------------------- rx192 pool packing


def test_pack_refuses_a_sequence_that_is_not_the_pool_width():
    """A longer insert used to be truncated to 200 bp and KEPT, with no stamp saying so."""
    mod = _load("rx192_build_big_pool", "rx192_build_big_pool_dec22.py")
    good = ["A" * 200, "ACGT" * 50]
    assert mod.pack(good).shape == (2, 200)

    with pytest.raises(SystemExit, match="not 200 bp"):
        mod.pack(["A" * 240])
    with pytest.raises(SystemExit, match="not 200 bp"):
        mod.pack(["A" * 199])
    assert mod.pack([]).shape == (0, 200)


def test_pack_still_marks_non_acgt_for_the_callers_filter():
    mod = _load("rx192_build_big_pool", "rx192_build_big_pool_dec22.py")
    X = mod.pack(["N" + "A" * 199])
    assert X[0, 0] == 255 and (X[0, 1:] == 0).all()


# --------------------------------------------------------------------------- rx190 readout


def test_selection_filename_carries_the_batch_size_the_composition_block_uses():
    mod = _load("rx190_readout", "rx190_readout_dec22.py")
    m = mod.SEL_RE.match("sel_rx190_union6_coverage_random_rep2_n100000.npz")
    assert m is not None
    assert m.group(1) == "union6" and m.group(2) == "coverage_random"
    assert m.group(3) == "2" and int(m.group(4)) == 100_000

    m2 = mod.SEL_RE.match("sel_rx190_random_epistemic_rep1_n50000.npz")
    assert m2 is not None and int(m2.group(4)) == 50_000, (
        "the realised-composition tail must come from the file name, not a hard-coded 100,000"
    )


def test_readout_denominator_is_the_manifest_not_whatever_was_found():
    """`base_none_rep*` members exist under --root but are not grid cells."""
    src = open(os.path.join(ANALYSIS, "rx190_readout_dec22.py")).read()
    code = "\n".join(ln for ln in src.splitlines() if not ln.lstrip().startswith("#"))
    assert "{len(done) + len(missing)}" not in code, (
        "the manifest denominator must not be inflated by cells outside the manifest"
    )
    assert re.search(r"missing = sorted\(expected - done\)", code)
    assert "manifest does not list" in src, "extra, unlisted cells must be reported"
