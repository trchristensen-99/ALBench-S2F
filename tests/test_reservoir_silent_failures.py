"""Regressions for reservoir defects that run, produce plausible output, and are wrong.

Each case below was measured, not reasoned about. They are marked ``xfail(strict=True)``
so the suite stays green while the defect is open: fixing one turns its XFAIL into a
XPASS failure, which is the signal to delete the marker rather than the test.

Nothing here needs a data asset.
"""

from __future__ import annotations

import inspect

import numpy as np
import pytest

from albench import registry as R

HELD_OUT = {"chr7", "chr13", "chr19", "chr21", "chrX"}


class _FakeGuide:
    """Deterministic stand-in for a student: 'activity' is GC content."""

    def predict(self, sequences):
        return np.array([(s.count("G") + s.count("C")) / max(len(s), 1) for s in sequences])


def _pool(n: int = 512, seed: int = 0) -> list[str]:
    rng = np.random.default_rng(seed)
    return ["".join(rng.choice(list("ACGT"), 200)) for _ in range(n)]


# --------------------------------------------------------------------------- registry


def test_ise_explore_actually_uses_its_high_selection_temperature():
    """FIXED by `_pin`. The factory merges `{**fixed, **kwargs}` and `Spec.build` passes
    every declared parameter, so the shared default temperature=1.0 used to overwrite
    this arm's fixed 4.0 and ise_explore was a byte-identical copy of ise_maximize."""
    assert R.get("ise_explore").build(seed=0).temperature == 4.0
    assert R.get("ise_maximize").build(seed=0).temperature == 1.0
    # an explicit override must still win over the arm's pinned value
    assert R.get("ise_explore").build(seed=0, temperature=0.25).temperature == 0.25


def test_fastseqprop_random_init_actually_starts_from_noise():
    """FIXED by `_pin`; same override order bug as ise_explore, on `init`."""
    assert R.get("fastseqprop_random_init").build(seed=0).init == "random"
    assert R.get("fastseqprop").build(seed=0).init == "pool"
    assert R.get("fastseqprop_random_init").build(seed=0, init="pool").init == "pool"


@pytest.mark.xfail(
    strict=True,
    reason="AdaLeadSampler stores self.kappa and never reads it; parents are always the "
    "single current best of each lineage, so the threshold is not applied.",
)
def test_adalead_kappa_changes_the_output():
    ctx = R.Context(task="k562", pool_sequences=_pool(), oracle=_FakeGuide())
    kw = dict(n_rounds=3, population=4, rollout=1)
    greedy, _ = R.get("adalead").generate(64, ctx, seed=3, kappa=0.0, **kw)
    loose, _ = R.get("adalead").generate(64, ctx, seed=3, kappa=1000.0, **kw)
    assert greedy != loose


@pytest.mark.xfail(
    strict=True,
    reason="EvoAugStructuralSampler normalises the five p_* into a categorical "
    "distribution (`probs / probs.sum()`), so they are relative weights, not the "
    "per-event probabilities the registry help and the docstring promise. "
    "p_deletion=1.0 yields a deletion in ~78% of sequences, and scaling all five "
    "together is a no-op.",
)
def test_evoaug_event_probabilities_are_probabilities():
    from albench.reservoir.evoaug_structural import EvoAugStructuralSampler

    base = _pool(256)
    p = dict(
        p_deletion=0.3, p_insertion=0.3, p_inversion=0.2, p_translocation=0.15, p_tandem_dup=0.1
    )
    a, _ = EvoAugStructuralSampler(seed=11, **p).generate(500, base_sequences=base)
    b, _ = EvoAugStructuralSampler(seed=11, **{k: v * 3 for k, v in p.items()}).generate(
        500, base_sequences=base
    )
    assert a != b, "tripling every p_* changed nothing: they are weights, not probabilities"


# ------------------------------------------------------------------ sampler behaviour


@pytest.mark.xfail(
    strict=True,
    reason="PartialMutagenesis floors the mutation count at 1 per sequence, so on a "
    "200-bp insert every rate below 0.0075 realises as 0.005. Four sweep cells "
    "collapse onto one reservoir.",
)
def test_mutagenesis_low_rates_are_distinguishable():
    from albench.reservoir.partial_mutagenesis import PartialMutagenesisSampler

    base = _pool(256)
    lo, _ = PartialMutagenesisSampler(seed=7, mutation_rate=0.001).generate(
        512, base_sequences=base
    )
    hi, _ = PartialMutagenesisSampler(seed=7, mutation_rate=0.004).generate(
        512, base_sequences=base
    )
    assert lo != hi


@pytest.mark.xfail(
    strict=True,
    reason="'normal' is a declared choice of mutation_rate_distribution, but it reads "
    "mean_rate/std_rate, neither of which the registry exposes; mutation_rate is "
    "silently ignored in that mode.",
)
def test_mutagenesis_normal_mode_respects_mutation_rate():
    from albench.reservoir.partial_mutagenesis import PartialMutagenesisSampler

    base = _pool(256)
    _, meta = PartialMutagenesisSampler(
        seed=1, mutation_rate_distribution="normal", mutation_rate=0.5
    ).generate(1000, base_sequences=base)
    assert meta.mutation_rate_actual.mean() == pytest.approx(0.5, abs=0.05)


@pytest.mark.xfail(
    strict=True,
    reason="MotifPlantedV2 keys its pre-drawn instance pools by TF name (`g[0].name`) "
    "while generate() looks them up by vocabulary ENTRY index, so entries that share a "
    "TF name all plant the last one's instances. The effective vocabulary is the number "
    "of distinct names, not the |V| stamped into the metadata.",
)
def test_motif_instance_pools_are_keyed_per_entry_not_per_tf_name(tmp_path, monkeypatch):
    from albench.reservoir.motif_planted_v2 import MotifPlantedV2Sampler

    # A self-contained CIS-BP-style MEME: several dissimilar PFMs share one TF name,
    # which is routine in the real database and is what triggers the aliasing.
    rng = np.random.default_rng(0)
    lines = ["MEME version 4", "", "ALPHABET= ACGT", "", "strands: + -", ""]
    k = 0
    for name in ("GATA1", "SP1", "CTCF", "MYC"):
        for version in range(3):
            width = 10
            core = rng.integers(0, 4, size=width)
            lines += [
                f"MOTIF M{1000 + k:05d}_3.{version} {name}",
                f"letter-probability matrix: alength= 4 w= {width} nsites= 100 E= 0",
            ]
            for pos in range(width):
                p = np.full(4, 0.02)
                p[core[pos]] = 0.94
                lines.append(" ".join(f"{x:.6f}" for x in p))
            lines.append("")
            k += 1
    meme = tmp_path / "pfms.meme"
    meme.write_text("\n".join(lines))
    monkeypatch.setenv("ALBENCH_CISBP_MEME", str(meme))
    monkeypatch.setenv("MOTIF_MEME_PATH", str(meme))

    s = MotifPlantedV2Sampler(seed=5, motif_set="pfm", vocab_cluster_at=0.90, vocab_trim_ic=0.5)
    vocab = s._build_vocab()
    assert len(s._inst) == len(vocab), (
        f"{len(vocab)} vocabulary entries share only {len(s._inst)} instance pools, so "
        f"{len(vocab) - len(s._inst)} entries plant another entry's motif"
    )


@pytest.mark.xfail(
    strict=True,
    reason="encode_accessibility centres every window on (start+end)//2, so drawing more "
    "sequences than there are peaks returns exact duplicates -- while the log line it "
    "prints at that moment claims the offset is re-drawn per draw.",
)
def test_encode_accessibility_oversubscribed_draw_is_not_duplicated():
    import sys
    import types

    import pandas as pd

    rng = np.random.default_rng(0)
    chrom_seq = "".join(rng.choice(list("ACGT"), 2_000_000))

    class _Rec:
        def __len__(self):
            return len(chrom_seq)

        def __getitem__(self, k):
            return chrom_seq[k]

    class _Fasta:
        def __init__(self, *a, **k):
            pass

        def __getitem__(self, c):
            return _Rec()

    mod = types.ModuleType("pyfaidx")
    mod.Fasta = _Fasta
    sys.modules.setdefault("pyfaidx", mod)

    from albench.reservoir.encode_accessibility import EncodeAccessibilitySampler

    s = EncodeAccessibilitySampler(seed=1, seq_len=200)
    starts = np.sort(rng.choice(1_500_000, size=500, replace=False)) + 10_000
    s._peaks = pd.DataFrame({"chrom": ["chr1"] * 500, "start": starts, "end": starts + 300})
    s.fasta = "/dev/null"
    seqs, _ = s.generate(2000)
    dup = 1 - len(set(seqs)) / len(seqs)
    assert dup < 0.01, f"{dup:.1%} exact duplicates"


# -------------------------------------------------------------------- holdout leakage


@pytest.mark.xfail(
    strict=True,
    reason="PhylogeneticZoonomiaSampler defaults to the validation chromosomes only; "
    "chr7/chr13 are assumed to have been dropped when the rate file was built and that "
    "assumption is never checked, although the file's own `chrom` column is loaded.",
)
def test_phylogenetic_zoonomia_default_excludes_all_held_out_chromosomes():
    """Unlike the two samplers tests/test_holdout_defaults.py covers, this one defaults
    to the three validation chromosomes only and relies on an unchecked claim that the
    rate file excluded chr7/chr13 upstream."""
    from albench.reservoir.motif_planted_v2 import PhylogeneticZoonomiaSampler

    default = (
        inspect.signature(PhylogeneticZoonomiaSampler.__init__).parameters["exclude_chroms"].default
    )
    missing = HELD_OUT - set(default)
    assert not missing, (
        f"default excludes only {default}; {sorted(missing)} are enforced nowhere in code "
        "(the rate file's own `chrom` column is read but never asserted against)"
    )


def test_zoonomia_derived_bases_exclude_held_out_chromosomes(tmp_path, monkeypatch):
    """FIXED. `_resolve_base_sequences()` read `z['sequences']` from the Zoonomia rate
    file with no chromosome filter, so `mutagenesis`/`evoaug` with base='zoonomia' drew
    from the validation chromosomes the `zoonomia` arm itself was fixed to exclude --
    the fix had reached one reader of the asset and not the others."""
    from albench.core import registry as CR

    rng = np.random.default_rng(0)
    n = 2000
    chroms = rng.choice(
        ["chr1", "chr2", "chr19", "chr21", "chrX"], size=n, p=[0.4, 0.4, 0.08, 0.07, 0.05]
    )
    tag = {c: "".join(rng.choice(list("ACGT"), 10)) for c in set(chroms)}
    seqs = np.array([tag[c] + "".join(rng.choice(list("ACGT"), 190)) for c in chroms])
    path = tmp_path / "zrates.npz"
    np.savez(
        path,
        sequences=seqs,
        subst_rate=np.full((n, 200), 0.2, dtype=np.float32),
        chrom=chroms,
        ccre_class=np.array(["pELS"] * n),
        phylop=np.zeros((n, 200), dtype=np.float32),
        n_species=241,
        excluded_chroms=np.array(["chr7", "chr13"]),
    )
    monkeypatch.setenv("ALBENCH_ZOONOMIA_RATES", str(path))

    got = CR._resolve_base_sequences("zoonomia", CR.Context(task="k562"), "test")
    by_tag = {t: c for c, t in tag.items()}
    leaked = sum(by_tag.get(s[:10], "?") in HELD_OUT for s in got)
    assert leaked == 0, f"{leaked} of {len(got)} base sequences are on a held-out chromosome"
