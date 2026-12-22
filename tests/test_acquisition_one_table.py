"""There is ONE acquisition table, and the AL loop builds from it.

``ACQ_REGISTRY`` and ``run_al.METHODS`` used to share only six names. Six registered
methods were unreachable from the AL loop; six methods the study actually runs --
``epistemic``, ``activity_normalized``, ``coverage_random``, ``coverage_epistemic``,
``expected_activity``, ``unc_then_diverse`` -- were absent from the registry, so they
could not be swept and ``albench list`` did not show them; and one class had two
spellings, one per table.

That is a class of bug, not an instance. Its last instance: a readout regex built from a
hand-kept copy of ``METHODS`` filed ``coverage_random`` as rule ``random`` -- inside the
control it is meant to be compared against -- and silently dropped four live methods.
``test_the_two_tables_are_one`` is what stops the tables diverging again.
"""

from __future__ import annotations

import pytest

from albench.acquisition import run_al
from albench.core.registry import ACQ_ALIASES, ACQ_REGISTRY, acq_names, get_acq

#: Every rule the study has run end to end. None of these was in the registry.
RUN_BY_THE_STUDY = (
    "random",
    "epistemic",
    "badge",
    "badge_epistemic_only",
    "badge_kmeanspp_only",
    "batchbald",
    "activity_normalized",
    "diversity_kmeans",
    "unc_then_diverse",
    "expected_activity",
    "coverage_random",
    "coverage_epistemic",
)


def test_the_two_tables_are_one():
    assert set(run_al.METHODS) == set(acq_names()), (
        "run_al.METHODS has drifted from the registry; it must be derived from it, not re-listed"
    )


@pytest.mark.parametrize("name", RUN_BY_THE_STUDY)
def test_every_rule_the_study_runs_is_registered_and_runnable(name):
    assert name in acq_names(), f"{name} cannot be swept and `albench list` does not show it"
    assert name in run_al.METHODS
    run_al.build_acq(name, seed=0)


@pytest.mark.parametrize("name", sorted(acq_names()))
def test_every_name_builds_through_the_loop_and_the_registry(name):
    a = run_al.build_acq(name, seed=0)
    b = get_acq(name).build(seed=0)
    assert type(a) is type(b), "the loop and the registry built different classes"


@pytest.mark.parametrize("name", sorted(ACQ_REGISTRY))
def test_every_knob_is_declared_with_a_default_and_help(name):
    """AGENTS.md: if it is not in `params`, nobody can sweep it, and that is the point."""
    spec = get_acq(name)
    for key, p in spec.params.items():
        assert p.help.strip(), f"{name}.{key} has no help"
        assert hasattr(p, "default"), f"{name}.{key} has no default"


def test_the_two_spellings_are_one_rule():
    assert ACQ_ALIASES == {
        "uncertainty_mcdropout": "epistemic",
        "uncertainty_activity_normalised": "activity_normalized",
    }
    for alias, canonical in ACQ_ALIASES.items():
        assert get_acq(alias) is get_acq(canonical)
        assert type(run_al.build_acq(alias, 0)) is type(run_al.build_acq(canonical, 0))
        assert alias not in ACQ_REGISTRY, "an alias must not be a second Spec"


def test_the_coverage_variants_differ_by_their_fixed_setting():
    """`within` is what makes them two arms; a shared default used to erase exactly this."""
    assert run_al.build_acq("coverage_random", 0).within == "random"
    assert run_al.build_acq("coverage_epistemic", 0).within == "epistemic"


def test_declared_knobs_reach_the_object():
    assert run_al.build_acq("coverage_random", 0, n_strata=25).n_strata == 25
    assert run_al.build_acq("unc_then_diverse", 0, oversample=1.0).oversample == 1.0
    # the existing --oversample command line still works
    assert run_al.build_acq("unc_then_diverse", 0, 7.0).oversample == 7.0


def test_an_undeclared_knob_is_refused_not_ignored():
    with pytest.raises(ValueError, match="unknown parameter"):
        run_al.build_acq("coverage_random", 0, n_stratas=25)


def test_the_three_exported_but_unreachable_classes_are_reachable():
    """CombinedAcquisition, EnsembleAcquisition and PriorKnowledgeAcquisition."""
    from albench.acquisition import (
        CombinedAcquisition,
        EnsembleAcquisition,
        PriorKnowledgeAcquisition,
    )

    assert isinstance(run_al.build_acq("combined", 0), CombinedAcquisition)
    assert isinstance(run_al.build_acq("ensemble_disagreement", 0), EnsembleAcquisition)
    assert isinstance(run_al.build_acq("prior_knowledge", 0), PriorKnowledgeAcquisition)


def test_the_params_a_run_records_resolve_to_the_registry_defaults():
    used = run_al._acq_params_used("coverage_random", 3, 4.0, {"n_strata": "7"})
    assert used == {"canonical_name": "coverage_random", "seed": 3, "n_strata": 7}
    # an alias records the canonical name, so an artefact says which rule it was
    assert run_al._acq_params_used("uncertainty_mcdropout", 0, 4.0, {})["canonical_name"] == (
        "epistemic"
    )


def test_an_unknown_acq_param_is_a_clear_refusal():
    with pytest.raises(SystemExit, match="unknown --acq-param"):
        run_al._acq_params_used("coverage_random", 0, 4.0, {"nope": "1"})


def test_a_half_registered_table_is_refused_not_silently_short():
    """`registry._bootstrap` logs an import failure and CONTINUES, which would leave
    `METHODS` quietly truncated -- the same silent failure in a new place."""
    from albench.acquisition import run_al as m

    assert set(m.REQUIRED_METHODS) <= set(m.METHODS)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("albench.core.registry.acq_names", lambda: ("random", "badge"))
        with pytest.raises(SystemExit, match="registry is incomplete"):
            m._methods()
