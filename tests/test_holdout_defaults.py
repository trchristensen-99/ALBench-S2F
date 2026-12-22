"""Reservoir samplers that read genomic sequence must exclude the test AND validation chromosomes by default (AGENTS.md house rule)."""

from __future__ import annotations

import inspect

HELD_OUT = {"chr7", "chr13", "chr19", "chr21", "chrX"}


def test_zoonomia_default_excludes_all_held_out_chromosomes():
    from albench.reservoir.zoonomia_orthologs import ZoonomiaOrthologSampler

    default = (
        inspect.signature(ZoonomiaOrthologSampler.__init__).parameters["exclude_chroms"].default
    )
    assert HELD_OUT <= set(default), f"Zoonomia sampler default excludes only {default}"


def test_encode_default_excludes_all_held_out_chromosomes():
    from albench.reservoir.encode_accessibility import EncodeAccessibilitySampler

    default = (
        inspect.signature(EncodeAccessibilitySampler.__init__).parameters["exclude_chroms"].default
    )
    assert HELD_OUT <= set(default)


def test_phylogenetic_zoonomia_measures_the_holdout_instead_of_assuming_it(tmp_path, monkeypatch):
    """Its exclude_chroms default covers only chr19/21/X: chr7/13 are "excluded upstream".

    That is an assumption about an asset file, and an identical assumption -- made once in
    `zoonomia` and not in `zoonomia_orthologs` -- is how 7.37% of one reservoir's regions
    came from validation chromosomes. A rebuilt rate file that still contains chr7 must
    fail at load, not produce a plausible pool.
    """
    import numpy as np
    import pytest

    from albench.reservoir.motif_planted_v2 import PhylogeneticZoonomiaSampler

    rates = tmp_path / "rates.npz"
    np.savez(
        rates,
        sequences=np.array(["ACGT" * 50] * 4, dtype=object),
        subst_rate=np.zeros((4, 200), np.float32),
        chrom=np.array(["chr1", "chr2", "chr7", "chr3"]),  # chr7 slipped back in
        ccre_class=np.array(["pELS"] * 4),
        phylop=np.zeros(4, np.float32),
        n_species=np.int64(241),
        excluded_chroms=np.array(["chr7", "chr13"]),  # ...and the file still claims it did not
    )
    s = PhylogeneticZoonomiaSampler(seed=0, rates_path=str(rates))
    with pytest.raises(RuntimeError, match="held-out chromosomes"):
        s._load_rates()
