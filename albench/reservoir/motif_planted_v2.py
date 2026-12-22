"""Motif-planted v2: GC-matched real-genomic background + denser motif planting.

Differences from `motif_planted`:
  1. Background = real genomic sequences sampled from the chr_train pool (GC-matched
     to K562 regulatory regions by construction), not pure uniform random.
  2. More motifs per sequence: 3-7 instead of 1-3 (matches typical regulatory
     element density at ~200bp).
  3. Includes reverse-complement motif variants (e.g. TGATTT plants alongside TATAAA's
     paradigm direction). Doubles effective motif set.
  4. Optional `preserve_native_motifs=True`: if a motif site already exists in the
     background, keep it instead of overwriting (avoids destroying real signal when
     planting our literal motif overrides it).

For consistency with the original motif_planted: same 9 K562 motifs, same task=k562
default, same sequence length 200bp.
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

from albench.reservoir.base import ReservoirSampler
from albench.reservoir.random_sampler import _dinuc_shuffle

logger = logging.getLogger(__name__)

_NUC_BYTES = np.frombuffer(b"ACGT", dtype=np.uint8)


def _vocab_consensus(
    task: str = "k562",
    *,
    meme: str | None = None,
    include_rc: bool = True,
) -> list[str]:
    """Consensus strings of the installed PFM vocabulary (CIS-BP, else JASPAR).

    This replaces the nine hardcoded consensus strings every sampler in this file used to
    scan for. Nine strings are not a vocabulary -- a 200 bp oligo holds about four sites, so
    nine motifs give almost no combinatorial space -- and one of them ('CTCFCC') was not a
    real CTCF site at all. Where a sampler needs literal strings to SCAN for (rather than
    PWMs to sample from), it takes them from the same vocabulary everything else uses, so
    the scan and the planting cannot drift apart.
    """
    from albench.motifs import vocabulary as V

    # Resolved here, not left to build(): its own default is None and it stamps the file's
    # mtime into the cache key before it would resolve one.
    motifs = V.build(
        meme=meme or os.environ.get("MOTIF_MEME_PATH") or V._default_meme(),
        human_only=(task == "k562"),
        cluster_at=0.90,
        trim_ic=0.5,
        max_len=12,
    )
    out = [m.consensus for m in motifs]
    if include_rc:
        out = sorted(set(out) | {_rc(c) for c in out})
    return out


def _bg_cache_path() -> Path:
    """Genomic-background pool used for planting/shuffling/mutating.

    RESERVOIR_BG_CACHE still wins, so an existing workflow can point this at the
    chr19/21/X pool to build a held-out, transform-matched VAL set. Otherwise it
    resolves through albench.paths like every other asset.
    """
    override = os.environ.get("RESERVOIR_BG_CACHE")
    if override:
        return Path(override)
    from albench.paths import resolve

    return Path(resolve("bg_cache"))


def _rc(s: str) -> str:
    """Reverse complement (no N handling)."""
    comp = {"A": "T", "T": "A", "C": "G", "G": "C"}
    return "".join(comp.get(b, "N") for b in s[::-1])


class MotifPlantedV2Sampler(ReservoirSampler):
    """Motif-planted v2 — GC-matched real backgrounds + denser planting.

    See module docstring for differences from MotifPlantedSampler.
    """

    def __init__(
        self,
        seed: int | None = None,
        min_motifs: int = 3,
        max_motifs: int = 7,
        motif_set: str = "pfm",
        include_rc_variants: bool = True,
        preserve_native_motifs: bool = True,
        vocab_cluster_at: float | None = 0.90,
        vocab_trim_ic: float = 0.0,
        vocab_max_len: int | None = None,
        vocab_size: int | None = None,
        vocab_meme: str | None = None,
        vocab_expressed: set[str] | None = None,
        plant_mode: str = "pwm_sample",
        cluster_mode: str = "representative",
        vocab_subset: str | None = None,
        motif_mutation_rate: float = 0.0,
        ct_bias: float = 0.0,
        instance_pool: int = 256,
        tier_weights: str | None = None,
        tier_scope: str = "site",
        native_min_len: int = 0,
    ) -> None:
        """Initialize sampler.

        Args:
            seed: Random seed.
            min_motifs: Minimum motifs planted per sequence.
            max_motifs: Maximum motifs planted per sequence (inclusive).
            motif_set: ``"pfm"``, the only value. The vocabulary is built from the
                installed PFM database (CIS-BP if present, else JASPAR) via
                :mod:`albench.motifs.vocabulary`, which is what the vocabulary-source
                and filter arms vary. The legacy ``"auto"``/``"k562"``/``"yeast"``
                hardcoded consensus lists are gone; ``plant_mode="consensus"`` is the
                memorisation control, and it stamps the PFM's own consensus.
            include_rc_variants: Also plant reverse-complement orientations.
            preserve_native_motifs: Keep motif matches already present in the
                background rather than overwriting them.
            vocab_cluster_at: JASPAR only -- collapse near-duplicate PFMs above this
                correlation. A tested factor: 0.90 gives ~242 motifs, 0.80 gives ~119.
            vocab_trim_ic: JASPAR only -- trim terminal positions below this
                per-position IC (bits). A tested factor.
            vocab_max_len: JASPAR only -- drop motifs longer than this after
                trimming. Bounds how many sites fit on one oligo.
            vocab_size: JASPAR only -- cap vocabulary size, most-informative first.
                This is the broad-coverage vs narrow-syntax knob.
            vocab_meme: Override the MEME PFM path (else env ``MOTIF_MEME_PATH``,
                else the JASPAR2022 CORE default).
            vocab_expressed: Optional TF gene symbols to keep, for the cell-type
                vocabulary arms.
            plant_mode: ``"pwm_sample"`` draws each instance from the PWM, so planted
                sites carry the variation real sites have. ``"consensus"`` stamps the
                single consensus string -- the memorisation control, since a model can
                learn a fixed string without learning binding preference.
            cluster_mode: What a vocabulary entry contains once PFMs are clustered.
                ``"representative"`` keeps only the highest-IC PFM per cluster.
                ``"sample_members"`` keeps every member and draws one per planted
                site, so the same binding preference is realised through the
                different matrices JASPAR actually holds for it. Either way |V| is
                counted in clusters, so coverage arithmetic is unaffected -- this
                changes what gets planted, not how much is claimed to be covered.
            vocab_subset: Restrict the vocabulary to a named TF set --
                ``"ct_enriched"`` (TFs active in the target cell types),
                ``"shared_core"`` (TFs whose binding preference is shared across cell
                types), or ``"syntax_core"`` (a deliberately small vocabulary, sized
                by ``vocab_size``, so that motif PAIRS are covered often enough to
                learn grammar). The first two read their TF lists from the ``tf_sets``
                asset; ``syntax_core`` needs no external data.
            motif_mutation_rate: Per-base mutation applied to each planted site AFTER
                it is drawn. Planting only consensus-strength sites teaches the model
                what a strong site looks like but nothing about weak ones, and real
                regulatory sequence is full of degraded sites. 0.0 disables.
            ct_bias: Fraction of planted sites drawn from the cell-type-enriched
                subset rather than the full vocabulary. 0.2 means "upweight K562/HepG2
                motifs to 20% of sites" without restricting the vocabulary to them,
                which was the explicit ask -- restricting entirely is too limited.
            instance_pool: Instances pre-drawn per motif under ``pwm_sample``.
                Reservoirs are generated at the 1M+ scale, so instances are drawn from
                this pool rather than freshly per plant.
            tier_weights: Plant from SEVERAL annotation tiers at once, as
                ``"shared_core=0.4,k562_only=0.3,hepg2_only=0.2,decoy=0.1"``. Weights are
                normalised and name the fraction of planted SITES (not sequences) drawn
                from each tier. This is the discrimination arm: ``vocab_subset`` restricts
                the vocabulary to one annotation class, so a student trained on it sees
                only motifs that are active here and never learns what an inactive one
                looks like -- every motif it has ever seen predicted activity. Tiers put
                active, cell-type-specific, other-cell-type and non-functional sites in
                the same corpus so the contrast is learnable.

                Tiers resolve against the ``tf_sets`` asset, for the K562 target:
                ``shared_core`` (active across cell types), ``k562_only`` (specific to
                the target), ``hepg2_only`` (annotated active in the OTHER cell type and
                so expected inactive here), ``ct_enriched``, ``k562``, ``hepg2``,
                ``other`` (in the vocabulary, in none of the annotated sets), and the
                synthetic ``decoy``. ``hepg2_only`` and ``other`` are the arms that test
                the annotation itself rather than trusting it: ChIP-derived activity
                calls are noisy, and a site the annotation says is dead here is only
                evidence of nothing if the oracle agrees.

                ``decoy`` plants a dinucleotide-preserving shuffle of a real motif
                instance -- same length, same dinucleotide composition, no binding
                preference. It separates "a motif-shaped thing sits here" from "THIS
                motif sits here", which is the confound a planted corpus otherwise
                carries: without it, a student can score well by detecting that the
                background was overwritten at all.

                Cannot be combined with ``vocab_subset`` (a tier draw needs the whole
                vocabulary to draw tiers FROM) or with ``ct_bias`` (both reweight the
                same draw, and together neither fraction is the realised one).
            tier_scope: Whether a tier is chosen per ``"site"`` or per ``"sequence"``.

                Under ``"site"`` every sequence is a blend in roughly the requested
                proportions. Under ``"sequence"`` each sequence commits to ONE tier and
                plants all of its sites from it, so the weights become the fraction of
                SEQUENCES that are purely cell-type-specific, purely shared, purely
                inactive-here, and so on, with the extra tier ``mixed`` naming sequences
                that still blend per site.

                These are different experiments and the second is usually the one worth
                running. A corpus of uniformly blended sequences lets a model do well by
                learning the average effect of "some motifs are present"; a corpus
                containing a pure-shared sequence and a pure-ct-specific sequence of
                otherwise identical construction forces the contrast between them to be
                the only thing that explains their different activity. Per-sequence purity
                is also what a real library looks like: enhancers are not uniform blends
                of every annotation class.
            native_min_len: Ignore native matches shorter than this when deciding which
                positions are already occupied. 0 keeps every match, which is the
                behaviour every arm built before 2026-11-24 used.

                This exists because native-motif protection silently caps planting
                density, and the cap scales with how many consensus strings get scanned.
                Measured over 200 sequences: motif_shared_core (71 entries) finds 3.8
                native matches and plants 5.10 sites of the 3-7 asked; motif_ct_enriched
                (152) finds 19.7 and plants 4.61; the unrestricted 628-entry vocabulary
                finds 179.4 and plants 2.21. A 200-bp window cannot hold 179 real binding
                sites -- the vocabulary contains consensus strings as short as 4 bp, and a
                given 4-mer occurs by chance about once per 256 bases, so most of those
                matches are arithmetic rather than biology. Protecting them fills
                ``occupied`` and planting then fails its 20 placement attempts.

                Setting this to 8 keeps the protection for sites long enough that a match
                means something and restores the asked-for density. It is NOT applied to
                the pre-existing arms, whose results are already measured under the old
                behaviour; changing those in passing would silently break comparability
                with every Arm A number.
        """
        if plant_mode not in ("pwm_sample", "consensus"):
            raise ValueError(f"plant_mode must be 'pwm_sample' or 'consensus', got {plant_mode!r}")
        if cluster_mode not in ("representative", "sample_members"):
            raise ValueError(
                f"cluster_mode must be 'representative' or 'sample_members', got {cluster_mode!r}"
            )
        if str(motif_set).lower() != "pfm":
            raise ValueError(
                f"motif_set must be 'pfm', got {motif_set!r}. The hardcoded consensus lists "
                "were removed on 2026-11-20; use plant_mode='consensus' for the memorisation "
                "control, which stamps the PFM's own consensus."
            )
        self._rng = np.random.default_rng(seed)
        self.min_motifs = min_motifs
        self.max_motifs = max_motifs
        self.motif_set = motif_set
        self.include_rc_variants = include_rc_variants
        self.preserve_native_motifs = preserve_native_motifs
        self.vocab_cluster_at = vocab_cluster_at
        self.vocab_trim_ic = vocab_trim_ic
        self.vocab_max_len = vocab_max_len
        self.vocab_size = vocab_size
        self.vocab_meme = vocab_meme
        self.vocab_expressed = vocab_expressed
        self.plant_mode = plant_mode
        self.cluster_mode = cluster_mode
        self.vocab_subset = vocab_subset
        if not 0.0 <= motif_mutation_rate <= 1.0:
            raise ValueError(f"motif_mutation_rate must be in [0,1], got {motif_mutation_rate}")
        if not 0.0 <= ct_bias <= 1.0:
            raise ValueError(f"ct_bias must be in [0,1], got {ct_bias}")
        self.motif_mutation_rate = motif_mutation_rate
        self.ct_bias = ct_bias
        self.instance_pool = instance_pool
        self.tier_weights = tier_weights
        if tier_scope not in ("site", "sequence"):
            raise ValueError(f"tier_scope must be 'site' or 'sequence', got {tier_scope!r}")
        self.tier_scope = tier_scope
        self.native_min_len = int(native_min_len)
        # Parse at construction, not at generate(): a typo in a tier name is a silent
        # reweighting of the whole corpus otherwise, and by the time generate() runs we
        # are inside an array task that has already paid for a GPU.
        self._tiers, self._tier_p = self._parse_tiers(tier_weights)
        if self._tiers and vocab_subset:
            raise ValueError(
                f"tier_weights and vocab_subset={vocab_subset!r} cannot be combined: "
                "vocab_subset restricts the vocabulary to one annotation class, which is "
                "the very set a tier draw has to choose BETWEEN. Drop vocab_subset and "
                "express the restriction as a tier weight of 1.0."
            )
        if self._tiers and ct_bias > 0:
            raise ValueError(
                f"tier_weights and ct_bias={ct_bias} both reweight the same per-site draw, "
                "so together neither number is the realised fraction. Express the "
                "cell-type upweighting as a tier weight instead."
            )
        if "mixed" in self._tiers:
            if tier_scope != "sequence":
                raise ValueError(
                    "the 'mixed' tier only means something with tier_scope='sequence', "
                    "where it names sequences that blend per site while the others commit "
                    "to one tier. Under tier_scope='site' EVERY sequence is already mixed, "
                    "so the weight would be silently meaningless."
                )
            if len(self._tiers) == 1:
                raise ValueError(
                    "'mixed' is the only tier, so there is nothing to mix: a mixed "
                    "sequence draws its sites from the OTHER tiers."
                )
        # The per-site distribution a `mixed` sequence uses: the other tiers, renormalised.
        # Precomputed so the inner loop does no arithmetic per sequence.
        self._mixed_tiers: tuple[str, ...] = ()
        self._mixed_p: np.ndarray | None = None
        if "mixed" in self._tiers:
            keep = [i for i, t in enumerate(self._tiers) if t != "mixed"]
            self._mixed_tiers = tuple(self._tiers[i] for i in keep)
            w = self._tier_p[keep]
            self._mixed_p = w / w.sum()
        self._tier_entries: dict[str, np.ndarray] = {}  # tier -> entry indices, lazy
        self._ct_entries: set[str] = set()
        self._bg_seqs: np.ndarray | None = None  # lazy
        self._vocab: list = []  # lazy: list[Motif], one representative per entry
        self._inst: dict[str, list[str]] = {}  # entry label -> pre-drawn instances
        self._native_consensus: list[str] = []  # every variant's consensus, for native scan

    # Tiers backed by a named list in the tf_sets asset, plus three that are not. "mixed"
    # is only meaningful under tier_scope="sequence", where it names a sequence that draws
    # each of its sites from a different tier instead of committing to one.
    _SYNTH_TIERS = ("other", "decoy", "mixed")

    @staticmethod
    def _parse_tiers(spec: str | None) -> tuple[tuple[str, ...], np.ndarray | None]:
        """Parse ``"a=0.4,b=0.6"`` into tier names and a normalised probability vector."""
        if not spec:
            return (), None
        names: list[str] = []
        w: list[float] = []
        for item in str(spec).split(","):
            item = item.strip()
            if not item:
                continue
            if "=" not in item:
                raise ValueError(
                    f"tier_weights entry {item!r} must be name=weight, as in "
                    "'shared_core=0.4,k562_only=0.3,hepg2_only=0.2,decoy=0.1'"
                )
            k, v = item.split("=", 1)
            try:
                f = float(v)
            except ValueError:
                raise ValueError(f"tier weight for {k.strip()!r} is not a number: {v!r}") from None
            if f < 0:
                raise ValueError(f"tier weight for {k.strip()!r} is negative: {f}")
            names.append(k.strip())
            w.append(f)
        if not names:
            raise ValueError(f"tier_weights parsed to nothing: {spec!r}")
        if len(set(names)) != len(names):
            raise ValueError(f"tier_weights names a tier twice: {spec!r}")
        arr = np.asarray(w, dtype=float)
        if arr.sum() <= 0:
            raise ValueError(f"tier weights sum to {arr.sum()}; at least one must be > 0")
        return tuple(names), arr / arr.sum()

    def _load_tf_sets(self) -> dict[str, set[str]]:
        import yaml

        from albench.paths import resolve as resolve_asset

        raw = yaml.safe_load(Path(resolve_asset("tf_sets")).read_text()) or {}
        return {
            k: {str(t).upper() for t in v}
            for k, v in raw.items()
            if not k.startswith("_") and isinstance(v, list)
        }

    def _resolve_tf_sets(self) -> tuple[set[str] | None, set[str]]:
        """Return (tf names to KEEP or None, cell-type-enriched tf names).

        ``syntax_core`` needs no external data -- it is just a small vocabulary, and
        ``vocab_size`` already expresses that. The other two subsets need real TF
        lists, so they fail with instructions rather than silently falling back to
        the full vocabulary, which would make the arms indistinguishable.
        """
        need_sets = self.vocab_subset in ("ct_enriched", "shared_core") or self.ct_bias > 0
        if not need_sets:
            return None, set()

        import yaml

        from albench.paths import resolve as resolve_asset

        sets = yaml.safe_load(Path(resolve_asset("tf_sets")).read_text()) or {}
        ct = {str(t).upper() for t in sets.get("ct_enriched", [])}
        shared = {str(t).upper() for t in sets.get("shared_core", [])}
        if self.vocab_subset == "ct_enriched" and not ct:
            raise ValueError("tf_sets has no 'ct_enriched' entry")
        if self.vocab_subset == "shared_core" and not shared:
            raise ValueError("tf_sets has no 'shared_core' entry")
        keep = {"ct_enriched": ct, "shared_core": shared}.get(self.vocab_subset)
        return (keep or None), ct

    def _mutate_site(self, s: str) -> str:
        """Degrade a planted site so the model also sees WEAK binding sites.

        Planting only consensus-strength instances teaches what a strong site looks
        like but nothing about the graded response real regulatory sequence shows.
        """
        if self.motif_mutation_rate <= 0:
            return s
        arr = np.frombuffer(s.encode("ascii"), dtype=np.uint8).copy()
        hit = self._rng.random(arr.size) < self.motif_mutation_rate
        if not hit.any():
            return s
        idx = np.where(hit)[0]
        code = np.searchsorted(_NUC_BYTES, arr[idx])
        shift = self._rng.integers(1, 4, size=idx.size)
        arr[idx] = _NUC_BYTES[(code + shift) % 4]
        return arr.tobytes().decode("ascii")

    def _build_vocab(self) -> list:
        """Load and filter the JASPAR vocabulary, then pre-draw planting instances."""
        if self._vocab:
            return self._vocab
        from albench.motifs import vocabulary as V

        # V.MEME_DEFAULT is None by design -- the PFM source is resolved lazily so it
        # can prefer CIS-BP when present and fall back to JASPAR, via albench.paths.
        meme = self.vocab_meme or os.environ.get("MOTIF_MEME_PATH") or V._default_meme()
        if not Path(meme).exists():
            raise FileNotFoundError(
                f"MEME PFM file not found: {meme}. Set vocab_meme= or the "
                f"MOTIF_MEME_PATH env var, or run `albench doctor` for how to obtain "
                f"the CIS-BP / JASPAR PFMs."
            )
        keep_tfs, ct_tfs = self._resolve_tf_sets()

        # One vocabulary ENTRY = one binding preference. Under cluster_mode
        # "sample_members" an entry carries every PFM JASPAR holds for that
        # preference, and each planted site draws one of them; under
        # "representative" the entry is just the highest-IC PFM.
        if self.cluster_mode == "sample_members":
            if not self.vocab_cluster_at:
                raise ValueError(
                    "cluster_mode='sample_members' needs a clustering threshold; "
                    "set vocab_cluster_at (e.g. 0.90). Without clustering every PFM "
                    "is already its own entry, which is cluster_mode='representative'."
                )
            groups = V.build_clusters(
                meme=meme,
                human_only=True,
                cluster_at=self.vocab_cluster_at,
                max_clusters=self.vocab_size,
                expressed=keep_tfs or self.vocab_expressed,
                trim_ic=self.vocab_trim_ic,
                max_len=self.vocab_max_len,
            )
        else:
            reps = V.build(
                meme=meme,
                human_only=True,
                cluster_at=self.vocab_cluster_at,
                max_motifs=self.vocab_size,
                expressed=keep_tfs or self.vocab_expressed,
                trim_ic=self.vocab_trim_ic,
                max_len=self.vocab_max_len,
            )
            groups = [[m] for m in reps]
        if not groups:
            raise ValueError(
                "Vocabulary is empty after filtering; loosen vocab_trim_ic / "
                "vocab_max_len / vocab_cluster_at."
            )

        # Pre-draw instances per entry. Two levels of variation, and each is a
        # separately testable choice:
        #   plant_mode   pwm_sample draws a different STRING per site from a given
        #                PFM; consensus stamps one literal (the memorisation control)
        #   cluster_mode sample_members draws a different PFM per site from within
        #                the cluster; representative always uses the same PFM
        # Reverse complement is an ORIENTATION of the same motif, not a second
        # motif, so it is drawn inside the entry rather than counted as its own
        # entry -- otherwise |V| and every coverage number double.
        self._vocab = []
        self._native_consensus = []
        n_members = []
        entry_tfs: list[set[str]] = []
        for g in groups:
            variants = list(g)
            if self.include_rc_variants:
                variants = variants + [m.revcomp() for m in g]
            label = g[0].name
            if self.plant_mode == "consensus":
                pool = sorted({m.consensus for m in variants})
            else:
                per = max(1, self.instance_pool // len(variants))
                pool = [s for m in variants for s in m.sample(self._rng, per)]
            self._inst[label] = pool
            if ct_tfs and any(t.upper() in ct_tfs for m in g for t in re.split(r"[:\-_.]", m.name)):
                self._ct_entries.add(label)
            self._vocab.append(g[0])
            self._native_consensus.extend(m.consensus for m in variants)
            n_members.append(len(g))
            # Same tokenisation the ct_bias path uses, so an entry is assigned to a tier
            # by exactly the rule that assigns it to the cell-type-enriched pool.
            entry_tfs.append({t.upper() for m in g for t in re.split(r"[:\-_.]", m.name) if t})

        if self._tiers:
            self._build_tier_index(entry_tfs)

        lens = np.array([m.length for m in self._vocab])
        nm = np.array(n_members)
        logger.info(
            f"MotifPlantedV2 vocabulary: {len(self._vocab)} entries "
            f"(cluster_mode={self.cluster_mode}, members/entry median={int(np.median(nm))} "
            f"max={nm.max()}, {int(nm.sum())} PFMs total), "
            f"length min={lens.min()} median={int(np.median(lens))} max={lens.max()}, "
            f"cluster_at={self.vocab_cluster_at}, trim_ic={self.vocab_trim_ic}, "
            f"max_len={self.vocab_max_len}, plant_mode={self.plant_mode}, "
            f"rc={'in-entry' if self.include_rc_variants else 'off'}"
        )
        return self._vocab

    def _build_tier_index(self, entry_tfs: list[set[str]]) -> None:
        """Map each requested tier to the vocabulary entries that belong to it.

        An entry may belong to several tiers (a TF can be both shared_core and k562), and
        that overlap is kept rather than resolved by priority: forcing a single assignment
        would silently shrink whichever tier lost the tie, and the weights would then not
        describe the corpus. A tier draw picks the tier first and then an entry uniformly
        within it, so overlap costs nothing.
        """
        sets = self._load_tf_sets()
        unknown = [t for t in self._tiers if t not in sets and t not in self._SYNTH_TIERS]
        if unknown:
            raise ValueError(
                f"tier_weights names {unknown} which the tf_sets asset does not define. "
                f"Available: {sorted(sets)} plus {list(self._SYNTH_TIERS)}."
            )

        annotated = set().union(*sets.values()) if sets else set()
        self._tier_entries = {}
        for t in self._tiers:
            if t == "mixed":
                # Not a vocabulary subset: a "mixed" SEQUENCE draws each of its sites from
                # the other tiers. It has no entries of its own and is resolved per site.
                self._tier_entries[t] = np.arange(len(self._vocab), dtype=int)
                continue
            if t == "decoy":
                # Drawn from the whole vocabulary and then shuffled, so every entry is
                # eligible; the tier is a transformation, not a subset.
                idx = np.arange(len(self._vocab), dtype=int)
            elif t == "other":
                idx = np.array(
                    [i for i, tf in enumerate(entry_tfs) if not (tf & annotated)], dtype=int
                )
            else:
                want = sets[t]
                idx = np.array([i for i, tf in enumerate(entry_tfs) if tf & want], dtype=int)
            self._tier_entries[t] = idx

        empty = [t for t in self._tiers if self._tier_entries[t].size == 0]
        if empty:
            # Dropping an empty tier would redistribute its weight to the others without
            # saying so, and the arm's label would then misdescribe the corpus it built.
            raise ValueError(
                f"tier(s) {empty} match no vocabulary entry, so the requested mixture "
                f"cannot be built. Vocabulary is {len(self._vocab)} entries; tier sizes "
                f"{ {t: int(self._tier_entries[t].size) for t in self._tiers} }. Loosen "
                "vocab_cluster_at / vocab_trim_ic / vocab_max_len, or drop the tier."
            )
        logger.info(
            "MotifPlantedV2 tiers: "
            + ", ".join(
                f"{t}={self._tier_entries[t].size} entries @ {p:.2f}"
                for t, p in zip(self._tiers, self._tier_p, strict=True)
            )
        )

    def _load_backgrounds(self) -> np.ndarray:
        if self._bg_seqs is None:
            z = np.load(_bg_cache_path(), allow_pickle=True)
            self._bg_seqs = np.array([str(s)[:200].ljust(200, "N") for s in z["sequences"]])
            logger.info(f"MotifPlantedV2: loaded {len(self._bg_seqs):,} genomic backgrounds")
        return self._bg_seqs

    def sample(self, candidates, n_samples, metadata=None):
        if n_samples > len(candidates):
            raise ValueError("n_samples cannot exceed number of candidates")
        return self._rng.choice(len(candidates), size=n_samples, replace=False).tolist()

    def generate(self, n_sequences: int, task: str = "k562") -> tuple[list[str], pd.DataFrame]:
        seq_len = 200 if task == "k562" else 80
        # The vocabulary comes from the installed PFM database, resolved by
        # albench.motifs.vocabulary._default_meme(), which PREFERS CIS-BP and falls back
        # to JASPAR. Planting draws by entry; native-motif detection scans for literal
        # strings, so it uses every variant's consensus (all cluster members and both
        # orientations), not just the entries we plant from.
        vocab = self._build_vocab()
        motifs = [m.consensus for m in vocab]
        motif_names = [m.name for m in vocab]
        # Filtered once, not per sequence: a short consensus is scanned against every
        # background otherwise, and the scan is the expensive half of generation.
        native_scan = [s for s in self._native_consensus if len(s) >= self.native_min_len]
        ct_pool = np.array(
            [i for i, nm in enumerate(motif_names) if nm in self._ct_entries], dtype=int
        )
        backgrounds = self._load_backgrounds() if task == "k562" else None

        sequences: list[str] = []
        n_planted_list: list[int] = []
        n_native_kept: list[int] = []
        planted_motifs_list: list[str] = []
        seq_tier_list: list[str] = []

        for i in range(n_sequences):
            # Background: real genomic if available, else uniform random
            if backgrounds is not None:
                bg_idx = self._rng.integers(0, len(backgrounds))
                core = list(backgrounds[bg_idx][:seq_len])
                # Pad if needed
                while len(core) < seq_len:
                    core.append(str(self._rng.choice(["A", "C", "G", "T"])))
            else:
                indices = self._rng.integers(0, 4, size=seq_len, dtype=np.uint8)
                core = list(_NUC_BYTES[indices].tobytes().decode("ascii"))

            # Locate native motif occurrences (if preserving)
            native = 0
            occupied = set()
            if self.preserve_native_motifs:
                core_str = "".join(core)
                for motif in native_scan:
                    pos = core_str.find(motif)
                    while pos != -1:
                        occupied |= set(range(pos, pos + len(motif)))
                        native += 1
                        pos = core_str.find(motif, pos + 1)

            n_plant = self._rng.integers(self.min_motifs, self.max_motifs + 1)
            site_tier: list[str] | None = None
            if self._tiers:
                # Tier first, then an entry uniformly inside it. Drawing the entry first
                # and rejecting would make the realised fractions depend on tier sizes
                # rather than on the weights that were asked for.
                if self.tier_scope == "sequence":
                    # One tier for the WHOLE sequence, so the corpus contains pure
                    # examples of each class rather than uniform blends of all of them.
                    seq_t = self._tiers[int(self._rng.choice(len(self._tiers), p=self._tier_p))]
                    if seq_t == "mixed":
                        picks = self._rng.choice(
                            len(self._mixed_tiers), size=n_plant, p=self._mixed_p
                        )
                        site_tier = [self._mixed_tiers[p] for p in picks]
                    else:
                        site_tier = [seq_t] * int(n_plant)
                else:
                    picks = self._rng.choice(len(self._tiers), size=n_plant, p=self._tier_p)
                    site_tier = [self._tiers[p] for p in picks]
                chosen_idx = np.array(
                    [
                        int(
                            self._tier_entries[t][self._rng.integers(0, self._tier_entries[t].size)]
                        )
                        for t in site_tier
                    ],
                    dtype=int,
                )
            elif ct_pool.size and self.ct_bias > 0:
                # Upweight, do not restrict: a fraction of sites come from the
                # cell-type-enriched entries, the rest from the whole vocabulary.
                from_ct = self._rng.random(n_plant) < self.ct_bias
                chosen_idx = np.where(
                    from_ct,
                    ct_pool[self._rng.integers(0, ct_pool.size, size=n_plant)],
                    self._rng.integers(0, len(motifs), size=n_plant),
                )
            else:
                chosen_idx = self._rng.integers(0, len(motifs), size=n_plant)
            planted_log = []
            for si, mi in enumerate(chosen_idx):
                mi = int(mi)
                # A fresh draw per plant, so the same motif appears as different
                # strings across the reservoir.
                pool = self._inst[motif_names[mi]]
                motif = self._mutate_site(pool[int(self._rng.integers(0, len(pool)))])
                label = motif_names[mi]
                if site_tier is not None:
                    tier = site_tier[si]
                    if tier == "decoy":
                        # Same length and dinucleotide composition, no binding
                        # preference: the control that separates "the background was
                        # overwritten here" from "this motif is here".
                        motif = _dinuc_shuffle(motif, self._rng)
                        label = f"decoy:{label}"
                    else:
                        label = f"{tier}:{label}"
                motif_len = len(motif)
                if motif_len >= seq_len:
                    continue
                for _ in range(20):
                    pos = int(self._rng.integers(0, seq_len - motif_len))
                    positions_needed = set(range(pos, pos + motif_len))
                    if not positions_needed & occupied:
                        for j, c in enumerate(motif):
                            core[pos + j] = c
                        occupied |= positions_needed
                        planted_log.append(label)
                        break

            sequences.append("".join(core))
            n_planted_list.append(len(planted_log))
            n_native_kept.append(native)
            planted_motifs_list.append(",".join(planted_log) if planted_log else "none")
            # Under sequence scope this is the sequence's class and the column the arm is
            # analysed on; under site scope every sequence is a blend and it says so.
            seq_tier_list.append(
                ("" if not self._tiers else (seq_t if self.tier_scope == "sequence" else "site"))
            )

        meta = pd.DataFrame(
            {
                "seq_idx": np.arange(n_sequences, dtype=np.int64),
                "method": "motif_planted_v2_pfm",
                "source": "generated",
                "vocab_size": len(motifs),  # entries (clusters), not orientations
                "plant_mode": self.plant_mode,
                "cluster_mode": self.cluster_mode,
                # Requested fractions; the REALISED ones are recoverable per site from the
                # "tier:motif" prefixes in planted_motifs, which is the number to report.
                "tier_weights": self.tier_weights or "",
                "tier_scope": self.tier_scope,
                "seq_tier": seq_tier_list,
                "planted_motifs": planted_motifs_list,
                "n_motifs_planted": np.array(n_planted_list, dtype=np.int32),
                "n_native_motifs_preserved": np.array(n_native_kept, dtype=np.int32),
            }
        )
        logger.info(
            f"MotifPlantedV2: {n_sequences:,} seqs, mean planted={np.mean(n_planted_list):.1f}, "
            f"mean native preserved={np.mean(n_native_kept):.1f}"
        )
        return sequences, meta


class MotifShuffledSampler(ReservoirSampler):
    """Motif-shuffled: take real genomic sequences, find motif occurrences, permute their positions.

    Preserves: the background bases, the set of motifs present.
    Changes: the positions of motifs (shuffled to other valid positions).

    This isolates the effect of motif POSITION/SPACING from motif PRESENCE — i.e.,
    does the model use only the motifs' identity or also their spatial arrangement?
    """

    def __init__(
        self,
        seed: int | None = None,
        include_rc_variants: bool = True,
    ) -> None:
        self._rng = np.random.default_rng(seed)
        self.include_rc_variants = include_rc_variants

    def _get_motifs(self, task: str) -> list[str]:
        return _vocab_consensus(task, include_rc=self.include_rc_variants)

    def sample(self, candidates, n_samples, metadata=None):
        if n_samples > len(candidates):
            raise ValueError("n_samples cannot exceed number of candidates")
        return self._rng.choice(len(candidates), size=n_samples, replace=False).tolist()

    def generate(
        self, n_sequences: int, base_sequences=None, task: str = "k562"
    ) -> tuple[list[str], pd.DataFrame]:
        # `base_sequences` is passed by exp1_1_scaling.py for pool-derived strategies
        if base_sequences is None or len(base_sequences) == 0:
            z = np.load(_bg_cache_path(), allow_pickle=True)
            base_sequences = [str(s) for s in z["sequences"]]

        base_arr = np.array([str(s) for s in base_sequences])
        motifs = self._get_motifs(task)
        seq_len = 200

        sequences: list[str] = []
        n_shuffled_list: list[int] = []
        motifs_found_list: list[str] = []

        chosen_idx = self._rng.choice(len(base_arr), size=n_sequences, replace=True)
        for i in range(n_sequences):
            seq = str(base_arr[chosen_idx[i]])[:seq_len].ljust(seq_len, "N")
            # Find motif occurrences
            sites: list[tuple[int, str]] = []
            for m in motifs:
                pos = seq.find(m)
                while pos != -1:
                    sites.append((pos, m))
                    pos = seq.find(m, pos + 1)
            if not sites:
                # No motifs to shuffle — return seq unchanged
                sequences.append(seq)
                n_shuffled_list.append(0)
                motifs_found_list.append("none")
                continue

            # Sort by position; extract non-overlapping subset (greedy)
            sites.sort()
            non_overlap = []
            last_end = -1
            for pos, m in sites:
                if pos >= last_end:
                    non_overlap.append((pos, m))
                    last_end = pos + len(m)

            # Erase motifs (replace with original bg bases — i.e., the original chars at those positions
            # WOULD be the motif itself; we need to fill with random ACGT or pick neutral fill).
            # Simplest: erase to random ACGT (since motif IS the original content, can't recover original bg).
            chars = list(seq)
            for pos, m in non_overlap:
                for j in range(len(m)):
                    chars[pos + j] = str(self._rng.choice(["A", "C", "G", "T"]))
            # Find new random non-overlapping positions for each motif
            occupied = set()
            placed = []
            for pos, m in non_overlap:
                for _ in range(20):
                    new_pos = int(self._rng.integers(0, seq_len - len(m)))
                    span = set(range(new_pos, new_pos + len(m)))
                    if not span & occupied:
                        for j, c in enumerate(m):
                            chars[new_pos + j] = c
                        occupied |= span
                        placed.append(m)
                        break
            sequences.append("".join(chars))
            n_shuffled_list.append(len(placed))
            motifs_found_list.append(",".join(placed))

        meta = pd.DataFrame(
            {
                "seq_idx": np.arange(n_sequences, dtype=np.int64),
                "method": "motif_shuffled",
                "source": "shuffled_from_pool",
                "motifs": motifs_found_list,
                "n_motifs_shuffled": np.array(n_shuffled_list, dtype=np.int32),
            }
        )
        logger.info(
            f"MotifShuffled: {n_sequences:,} seqs, mean motifs shuffled={np.mean(n_shuffled_list):.1f}"
        )
        return sequences, meta


class PhylogeneticZoonomiaSampler(ReservoirSampler):
    """Phylogenetic-variation reservoir driven by real Zoonomia per-position rates.

    ``data/zoonomia/per_position_rates.npz`` holds, for 199,373 cCRE regions of
    200bp, the per-position substitution rate across 241 mammals together with the
    matching sequence, phyloP score and cCRE class. chr7 and chr13 are already
    excluded upstream; chr19/chr21/chrX are dropped by the exclude_chroms default,
    so no holdout chromosome leaks in.

    Using those rates rather than one flat rate is the point of this reservoir: a
    flat rate mutates a conserved TF binding site as readily as unconstrained
    flanking sequence, which is precisely the signal phylogenetic variation is
    supposed to carry. Rates must be paired with the region they were measured on,
    so sequences default to the regions in the rate file.

    ``rate_mode`` gives three arms that separate the amount of mutation from its
    distribution:

    ``flat``
        One rate everywhere (``mut_rate``). The control, and the previous behaviour.
    ``per_position_matched``
        Real per-position rates rescaled so the mean load equals ``mut_rate``.
        Isolates *where* mutations fall from *how many* there are -- the comparison
        that actually tests whether conservation-awareness helps.
    ``per_position``
        Real rates as measured (mean ~0.22 substitutions per position across 241
        mammals), i.e. the true divergence load.
    """

    DEFAULT_RATE = 0.02

    def __init__(
        self,
        seed: int | None = None,
        mut_rate: float | None = None,
        rate_mode: str = "per_position_matched",
        rates_path: str | None = None,
        ti_tv: float = 2.0,
        exclude_chroms: tuple[str, ...] = ("chr19", "chr21", "chrX"),
        ccre_classes: tuple[str, ...] = (),
    ) -> None:
        """Initialize sampler.

        Args:
            seed: Random seed.
            mut_rate: Mean per-position substitution rate for ``flat`` and
                ``per_position_matched``. Ignored by ``per_position``.
            rate_mode: ``"flat"``, ``"per_position_matched"`` or ``"per_position"``.
            rates_path: Override the rate file (else env ``ZOONOMIA_RATES``, else
                ``data/zoonomia/per_position_rates.npz``).
            ti_tv: Transition/transversion ratio. Mammalian substitution is
                transition-biased at roughly 2:1, so drawing uniformly among the
                three alternative bases produces the wrong mutation spectrum.
                Set to 1.0 for a uniform spectrum.
            exclude_chroms: Chromosomes to drop. Defaults to the validation
                chromosomes (chr19, chr21, chrX); the test pair (chr7, chr13) is
                already excluded upstream when the rate file is built, so the
                default leaves all five holdout chromosomes out. Until Nov 17 2026
                this defaulted to (), so 7.37% of every pool was a lightly mutated
                copy of a validation-chromosome cCRE and leaked into training.
            ccre_classes: Restrict to these cCRE classes (e.g. ``("pELS", "dELS")``).
                Empty keeps all.
        """
        if rate_mode not in ("flat", "per_position", "per_position_matched"):
            raise ValueError(
                f"rate_mode must be flat/per_position/per_position_matched, got {rate_mode!r}"
            )
        if ti_tv <= 0:
            raise ValueError(f"ti_tv must be > 0, got {ti_tv}")
        self._rng = np.random.default_rng(seed)
        self.mut_rate = mut_rate or self.DEFAULT_RATE
        self.rate_mode = rate_mode
        self.rates_path = rates_path
        self.ti_tv = ti_tv
        self.exclude_chroms = tuple(exclude_chroms)
        self.ccre_classes = tuple(ccre_classes)
        self._cache: dict | None = None

    def sample(self, candidates, n_samples, metadata=None):
        if n_samples > len(candidates):
            raise ValueError("n_samples cannot exceed number of candidates")
        return self._rng.choice(len(candidates), size=n_samples, replace=False).tolist()

    def _load_rates(self) -> dict:
        """Load Zoonomia rates and their matching sequences."""
        if self._cache is not None:
            return self._cache
        from albench.paths import resolve

        path = Path(resolve("zoonomia_rates", self.rates_path or os.environ.get("ZOONOMIA_RATES")))
        if not path.exists():
            raise FileNotFoundError(
                f"Zoonomia rate file not found: {path}. Set rates_path= or the "
                f"ZOONOMIA_RATES env var, or use rate_mode='flat'."
            )
        z = np.load(path, allow_pickle=True)
        seqs = np.array([str(s) for s in z["sequences"]])
        rates = np.asarray(z["subst_rate"], dtype=np.float32)
        chrom = np.asarray(z["chrom"]).astype(str)
        ccre = np.asarray(z["ccre_class"]).astype(str)
        phylop = np.asarray(z["phylop"], dtype=np.float32)

        keep = np.ones(len(seqs), dtype=bool)
        if self.exclude_chroms:
            keep &= ~np.isin(chrom, np.array(self.exclude_chroms))
        if self.ccre_classes:
            keep &= np.isin(ccre, np.array(self.ccre_classes))
        if not keep.any():
            raise ValueError("No Zoonomia regions survive exclude_chroms/ccre_classes filters.")

        seqs, rates, chrom, ccre, phylop = (
            seqs[keep],
            rates[keep],
            chrom[keep],
            ccre[keep],
            phylop[keep],
        )
        # The holdout, measured on what survived rather than assumed from the default.
        # `exclude_chroms` defaults to the validation trio alone because chr7/chr13 are
        # "already excluded upstream" -- an assumption about an asset file that nothing
        # checked. The same assumption, made once in `zoonomia` and not in
        # `zoonomia_orthologs`, is how 7.37% of one reservoir's regions came from
        # validation chromosomes. A rebuilt rate file, or a caller passing a narrower
        # exclude_chroms=, now fails here instead of in the results.
        from albench.core.holdouts import assert_no_heldout_chroms

        assert_no_heldout_chroms(chrom, "PhylogeneticZoonomiaSampler rate file")
        # Rates are per-position probabilities; guard against NaN from unaligned bases.
        rates = np.nan_to_num(rates, nan=0.0)
        excluded = np.asarray(z["excluded_chroms"]).astype(str).tolist()
        logger.info(
            f"Zoonomia: {len(seqs):,} regions x {rates.shape[1]}bp, "
            f"{int(z['n_species'])} species, mean subst_rate={rates.mean():.4f}, "
            f"chroms excluded upstream={excluded}"
            + (f" + {list(self.exclude_chroms)}" if self.exclude_chroms else "")
        )
        self._cache = dict(seqs=seqs, rates=rates, chrom=chrom, ccre=ccre, phylop=phylop)
        return self._cache

    def _substitute(self, seq_bytes: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Apply transition-biased substitutions at masked positions.

        ``seq_bytes`` is (n, L) uint8 ASCII; ``mask`` is (n, L) bool. Positions that
        are not A/C/G/T are left alone.
        """
        # index into ACGT; -1 for anything else (N etc.)
        code = np.full(seq_bytes.shape, -1, dtype=np.int8)
        for i, b in enumerate(b"ACGT"):
            code[seq_bytes == b] = i
        mask = mask & (code >= 0)

        # Transition partner: A<->G (0<->2), C<->T (1<->3)
        transition = np.array([2, 3, 0, 1], dtype=np.int8)
        # The two transversion partners for each base
        transversion = np.array([[1, 3], [0, 2], [1, 3], [0, 2]], dtype=np.int8)

        idx = np.where(mask)
        n_mut = idx[0].size
        if n_mut == 0:
            return seq_bytes
        base = code[idx]
        # Ti/Tv is the aggregate count ratio (~2 in mammals), so with one transition
        # partner and two transversion partners we need P(ti)/(1-P(ti)) = ti_tv,
        # i.e. P(ti) = R/(R+1). Using R/(R+2) -- the per-substitution-type
        # convention -- halves the realised ratio.
        p_ti = self.ti_tv / (self.ti_tv + 1.0)
        is_ti = self._rng.random(n_mut) < p_ti
        which_tv = self._rng.integers(0, 2, size=n_mut)
        new = np.where(is_ti, transition[base], transversion[base, which_tv])

        out = seq_bytes.copy()
        out[idx] = np.frombuffer(b"ACGT", dtype=np.uint8)[new]
        return out

    def generate(
        self, n_sequences: int, base_sequences=None, task: str = "k562"
    ) -> tuple[list[str], pd.DataFrame]:
        seq_len = 200
        use_real = self.rate_mode != "flat"

        if use_real:
            if base_sequences is not None and len(base_sequences) > 0:
                raise ValueError(
                    "rate_mode='%s' pairs each per-position rate vector with the region "
                    "it was measured on, so base_sequences cannot be supplied. Use "
                    "rate_mode='flat' to mutate arbitrary sequences." % self.rate_mode
                )
            cache = self._load_rates()
            base_arr = cache["seqs"]
            rate_arr = cache["rates"]
            chrom_arr = cache["chrom"]
            ccre_arr = cache["ccre"]
            phylop_arr = cache["phylop"]
        else:
            if base_sequences is None or len(base_sequences) == 0:
                z = np.load(_bg_cache_path(), allow_pickle=True)
                base_sequences = [str(s) for s in z["sequences"]]
            base_arr = np.array([str(s) for s in base_sequences])
            rate_arr = None
            chrom_arr = ccre_arr = phylop_arr = None

        idx = self._rng.choice(len(base_arr), size=n_sequences, replace=True)

        # Encode chosen backgrounds as an (n, L) uint8 ASCII matrix.
        padded = np.array(
            [str(base_arr[i])[:seq_len].ljust(seq_len, "N") for i in idx], dtype=f"U{seq_len}"
        )
        seq_bytes = padded.view(np.uint32).astype(np.uint8).reshape(n_sequences, seq_len)

        if use_real:
            rates = rate_arr[idx]
            if self.rate_mode == "per_position_matched":
                # Preserve the shape of the conservation profile, match the mean load.
                observed = rates.mean()
                if observed <= 0:
                    raise ValueError("Zoonomia rates are all zero; cannot rescale.")
                rates = np.clip(rates * (self.mut_rate / observed), 0.0, 1.0)
            mask = self._rng.random((n_sequences, seq_len)) < rates
        else:
            mask = self._rng.random((n_sequences, seq_len)) < self.mut_rate

        mutated = self._substitute(seq_bytes, mask)
        n_mut_list = (mutated != seq_bytes).sum(axis=1).astype(np.int32)
        sequences = [row.tobytes().decode("ascii") for row in mutated]

        cols = {
            "seq_idx": np.arange(n_sequences, dtype=np.int64),
            "method": f"phylogenetic_zoonomia_{self.rate_mode}",
            "source": "pool_with_zoonomia_mutations",
            "n_mutations": n_mut_list,
            "mut_rate": self.mut_rate if self.rate_mode != "per_position" else np.float32(np.nan),
            "rate_mode": self.rate_mode,
            "ti_tv": self.ti_tv,
        }
        if use_real:
            cols["region_idx"] = idx.astype(np.int64)
            cols["chrom"] = chrom_arr[idx]
            cols["ccre_class"] = ccre_arr[idx]
            cols["mean_phylop"] = phylop_arr[idx].mean(axis=1).astype(np.float32)
        meta = pd.DataFrame(cols)

        logger.info(
            f"PhylogeneticZoonomia[{self.rate_mode}]: {n_sequences:,} seqs, "
            f"mean mutations={n_mut_list.mean():.1f}/{seq_len}bp "
            f"({n_mut_list.mean() / seq_len:.2%} per position), ti_tv={self.ti_tv}"
        )
        return sequences, meta
