"""Real motif vocabulary from JASPAR PFMs, replacing the 9 hardcoded consensus strings.

WHY THIS REPLACES THE OLD LIST
`albench/reservoir/motif_planted_v2.py` planted from nine hardcoded consensus strings, one of which
('CTCFCC') is not valid DNA. Two problems beyond the typo:

  1. NINE MOTIFS IS NOT A VOCABULARY. A 200 bp oligo holds ~4 motifs, so nine motifs give almost no
     combinatorial space and cannot teach a model to generalise to the motifs that actually appear
     in the evaluation sets.
  2. PLANTING A FIXED CONSENSUS IS THE LEAKAGE MODE WE WERE WARNED ABOUT. If every FOXA1 site is
     the identical string at a predictable spacing, a model can memorise that string and its
     effect rather than learning binding preference. Sampling each instance FROM THE PWM gives the
     natural variation real sites have, so the model must learn the preference to benefit.

So instances are sampled from the position probability matrix, not stamped from a consensus.

SELECTING THE VOCABULARY
Which motifs to include is a scientific choice, not a default, and is deliberately parameterised:
  --taxon        restrict to a JASPAR collection (human CORE by default, via the API)
  --max_motifs   cap the vocabulary size, taking the most informative first
  --cluster_at   collapse near-duplicate PFMs above a similarity threshold, since JASPAR carries
                 many closely related versions of the same factor and treating them as distinct
                 inflates the apparent vocabulary
  --expressed    optional list of TF genes to keep (e.g. expressed in K562), for the cell-type
                 vocabulary arms

Information content is used for ranking because a low-IC motif is nearly a random string: planting
it teaches nothing and it would be found by chance in any background.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def _default_meme() -> str:
    """Default PFM source: CIS-BP if present, else JASPAR.

    CIS-BP is preferred for the vocabulary arms because it covers far more human TFs;
    JASPAR remains the fallback so a fresh clone with only JASPAR still works.
    """
    from albench.paths import resolve

    for key in ("cisbp_meme", "jaspar_meme"):
        p = resolve(key, required=False)
        if p:
            return str(p)
    return str(resolve("jaspar_meme"))  # raises with instructions


MEME_DEFAULT = None  # resolved lazily; see _default_meme()
_ACGT = np.array(list("ACGT"))


@dataclass
class Motif:
    mid: str
    name: str
    pwm: np.ndarray  # (L, 4) probabilities

    @property
    def length(self) -> int:
        return self.pwm.shape[0]

    @property
    def info_content(self) -> float:
        """Total information content in bits: 2L minus the per-position entropy."""
        p = np.clip(self.pwm, 1e-9, 1.0)
        return float(np.sum(2.0 + np.sum(p * np.log2(p), axis=1)))

    @property
    def consensus(self) -> str:
        return "".join(_ACGT[np.argmax(self.pwm, axis=1)])

    @property
    def per_position_ic(self) -> np.ndarray:
        """Information content in bits at each position, shape (L,)."""
        p = np.clip(self.pwm, 1e-9, 1.0)
        return 2.0 + np.sum(p * np.log2(p), axis=1)

    def sample(self, rng: np.random.Generator, n: int = 1) -> list[str]:
        """Draw instances FROM the PWM, so planted sites carry realistic variation.

        Vectorised by inverse-CDF: reservoirs are generated at the 1M+ scale, where a
        per-position rng.choice loop dominates generation time.
        """
        cum = np.cumsum(self.pwm, axis=1)[:, :3]  # (L, 3)
        u = rng.random((n, self.length))
        idx = (u[:, :, None] >= cum[None, :, :]).sum(axis=2)
        chars = _ACGT[idx]  # (n, L)
        return ["".join(row) for row in chars]

    def trim(self, min_position_ic: float) -> "Motif":
        """Trim terminal positions carrying less than `min_position_ic` bits.

        Many JASPAR PFMs pad the informative core with low-information flanks. Those
        flanks lengthen the motif without adding specificity, and motif length bounds
        how many sites fit on a 200bp oligo -- so the padding silently caps the
        motifs-per-sequence knob. Only the ends are trimmed; interior low-IC
        positions are part of the motif (e.g. the spacer in a dimeric site).
        """
        ic = self.per_position_ic
        keep = np.where(ic >= min_position_ic)[0]
        if len(keep) == 0:
            return self
        lo, hi = int(keep[0]), int(keep[-1]) + 1
        if lo == 0 and hi == self.length:
            return self
        return Motif(self.mid, self.name, self.pwm[lo:hi].copy())

    def revcomp(self) -> "Motif":
        return Motif(self.mid + "_rc", self.name + "(-)", self.pwm[::-1, ::-1].copy())


def _tf_name(raw: str) -> str:
    """The TF name out of a MEME MOTIF line, without swallowing a version number.

    The rule used to be ``raw.split(".")[-1]``, which turns "MA0004.1.Arnt" into "Arnt" as
    intended but turns any accession ending in a version -- "M01234.10" -- into "10". In the
    CIS-BP vocabulary that collapsed 969 motifs onto 597 distinct names, with a single "10"
    standing in for dozens of different factors. Counting motifs still worked; naming them
    did not, which is exactly what a motif-identity analysis needs.

    So: take the last dot-component that is not purely a number, and fall back to the whole
    string when every component is numeric.
    """
    parts = [p for p in raw.split(".") if p]
    named = [p for p in parts if not p.isdigit()]
    return named[-1] if named else raw


def parse_meme(path: str | None = None) -> list[Motif]:
    path = path or _default_meme()
    motifs, cur, rows, width = [], None, [], None
    with open(path) as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line.startswith("MOTIF"):
                if cur and rows:
                    motifs.append(Motif(cur[0], cur[1], np.array(rows, dtype=np.float64)))
                parts = line.split()
                mid = parts[1]
                name = parts[2] if len(parts) > 2 else mid
                name = _tf_name(name)
                cur, rows, width = (mid, name), [], None
            elif line.startswith("letter-probability"):
                m = re.search(r"w=\s*(\d+)", line)
                width = int(m.group(1)) if m else None
                rows = []
            elif cur is not None and width is not None and len(rows) < width:
                vals = line.split()
                if len(vals) == 4:
                    try:
                        rows.append([float(v) for v in vals])
                    except ValueError:
                        pass
    if cur and rows:
        motifs.append(Motif(cur[0], cur[1], np.array(rows, dtype=np.float64)))
    for m in motifs:  # renormalise defensively
        m.pwm /= np.clip(m.pwm.sum(axis=1, keepdims=True), 1e-9, None)
    return motifs


def human_core_ids(timeout: int = 60) -> set[str] | None:
    """JASPAR CORE matrix IDs for Homo sapiens. Returns None if the API is unreachable."""
    ids, url = (
        set(),
        (
            "https://jaspar.elixir.no/api/v1/matrix/"
            "?collection=CORE&tax_id=9606&page_size=1000&format=json"
        ),
    )
    try:
        while url:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                d = json.load(r)
            ids.update(x["matrix_id"] for x in d.get("results", []))
            url = d.get("next")
    except Exception:
        return None
    return ids or None


def _pwm_similarity(
    a: np.ndarray,
    b: np.ndarray,
    min_overlap: int = 6,
    min_overlap_frac: float = 0.8,
) -> float:
    """Best-offset Pearson correlation between two PFMs, taking the better strand.

    The overlap requirement is doing real work here and the defaults are not
    cosmetic. This function takes a MAX over every offset and both strands, which is
    of order (La + Lb) x 2 comparisons -- so with a permissive overlap floor it is a
    max over dozens of short windows, and the largest of dozens of correlations on a
    handful of numbers is high by chance. A 4-position floor (16 values) let
    genuinely unrelated factors cluster together: E2F7, IRF7 and HOXC11 all landed in
    one group with ZNF8 despite completely different consensuses.

    Requiring the overlap to cover ``min_overlap_frac`` of the SHORTER motif (and at
    least ``min_overlap`` positions) means a reported similarity refers to the motifs
    as wholes rather than to some short window inside them.
    """
    best = -1.0
    for bb in (b, b[::-1, ::-1]):
        la, lb = len(a), len(bb)
        need = max(min_overlap, int(np.ceil(min_overlap_frac * min(la, lb))))
        for off in range(-(lb - 1), la):
            s, e = max(0, off), min(la, off + lb)
            if e - s < need:
                continue
            x = a[s:e].ravel()
            y = bb[s - off : e - off].ravel()
            # Pearson by sums rather than np.corrcoef: this is called O(n^2) times
            # when clustering a vocabulary, and corrcoef's covariance-matrix
            # construction dominated the runtime (~5 ms per comparison, which put a
            # single vocabulary build in the tens of minutes).
            n = x.size
            sx, sy = x.sum(), y.sum()
            vx = n * x.dot(x) - sx * sx
            vy = n * y.dot(y) - sy * sy
            if vx <= 1e-12 or vy <= 1e-12:
                continue
            r = (n * x.dot(y) - sx * sy) / np.sqrt(vx * vy)
            if r > best:
                best = float(r)
    return best


def cluster_groups(motifs: list[Motif], threshold: float = 0.90) -> list[list[Motif]]:
    """Greedy single-link-ish grouping of near-duplicate PFMs.

    Returns one list per group, highest-IC motif first. Groups form by walking motifs
    in descending IC and attaching each to the first existing group whose seed it
    matches at ``threshold``.

    WHY GROUP AT ALL. JASPAR ships multiple versioned matrices for the same factor
    (MA0004.1 / MA0004.2) plus paralogues whose PFMs are nearly identical. Treating
    those as distinct vocabulary entries inflates |V| and corrupts any per-motif or
    per-motif-pair coverage number, because "700 motifs" is really a few hundred
    distinct binding preferences counted several times over.

    WHAT GROUPING DOES *NOT* REQUIRE. Grouping fixes the COUNTING unit. It does not
    oblige us to throw the other members away when generating sequences -- see
    ``build_clusters`` and the sampler's ``cluster_mode``, which keep every member as
    an alternative realisation of the same binding preference.
    """
    order = sorted(motifs, key=lambda m: -m.info_content)
    groups: list[list[Motif]] = []
    for m in order:
        for g in groups:
            if _pwm_similarity(m.pwm, g[0].pwm) >= threshold:
                g.append(m)
                break
        else:
            groups.append([m])
    return groups


def cluster(motifs: list[Motif], threshold: float = 0.90) -> list[Motif]:
    """Keep the highest-IC motif of each near-duplicate group.

    Thin wrapper over :func:`cluster_groups` so both paths share one implementation.
    """
    return [g[0] for g in cluster_groups(motifs, threshold)]


def build(
    meme: str | None = None,
    human_only: bool = True,
    cluster_at: float | None = 0.90,
    max_motifs: int | None = None,
    min_ic: float = 6.0,
    expressed: set[str] | None = None,
    trim_ic: float = 0.0,
    max_len: int | None = None,
) -> list[Motif]:
    """Assemble a motif vocabulary from a MEME file.

    Args:
        meme: Path to a MEME-format PFM file (JASPAR2022 CORE by default).
        human_only: Restrict to Homo sapiens CORE matrices via the JASPAR API.
        cluster_at: Collapse near-duplicate PFMs above this correlation. This is the
            filter that does the real work -- roughly two-thirds of human CORE is
            near-duplicate, so skipping it inflates every coverage number.
        max_motifs: Cap vocabulary size, most-informative first.
        min_ic: Drop motifs below this total information content. JASPAR CORE is
            already curated, so at the default of 6 bits this removes nothing; it
            matters only for uncurated PFM sources.
        expressed: Optional TF gene symbols to keep (the cell-type vocabulary arms).
        trim_ic: Trim terminal positions below this per-position IC, in bits.
            Applied BEFORE clustering, since trimming can make two padded PFMs
            resolve as the same motif.
        max_len: Drop motifs longer than this after trimming. Length bounds how many
            sites fit on an oligo, so this and `trim_ic` together set the ceiling on
            the motifs-per-sequence knob.

    Returns:
        Motifs sorted by descending information content.
    """
    key = _cache_key(meme, human_only, cluster_at, max_motifs, min_ic, expressed, trim_ic, max_len)
    cached = _cache_load(key)
    if cached is not None:
        return cached

    meme = meme or _default_meme()
    ms = parse_meme(meme)
    # The human filter queries the JASPAR API for Homo sapiens CORE matrix IDs, so it
    # only means anything for JASPAR-style IDs (MA1234.1). CIS-BP archives are already
    # per-species -- we request Homo_sapiens -- so applying the JASPAR filter to
    # CIS-BP IDs (M00099_3.10) would match nothing and empty the vocabulary.
    jaspar_style = sum(bool(re.match(r"^MA\d+\.\d+$", m.mid)) for m in ms)
    if human_only and jaspar_style < 0.5 * max(len(ms), 1):
        import logging

        logging.getLogger(__name__).info(
            "human_only: IDs are not JASPAR-style (%d/%d), so the source is treated as "
            "already species-filtered and the JASPAR API filter is skipped",
            jaspar_style,
            len(ms),
        )
        human_only = False
    if human_only:
        ids = human_core_ids()
        if ids:
            ms = [
                m
                for m in ms
                if m.mid in ids or m.mid.split(".")[0] in {i.split(".")[0] for i in ids}
            ]
        else:
            # Silently keeping all taxa would change the vocabulary from ~242 motifs
            # to 700+ without anything in the output saying so, and every coverage
            # number downstream would then be wrong. Fail loudly instead.
            raise RuntimeError(
                "human_only=True but the JASPAR API is unreachable, so Homo sapiens "
                "IDs could not be fetched. Skipping the filter would silently change "
                "the vocabulary, so this is an error. Retry with network access or "
                "pass human_only=False deliberately."
            )
    if expressed:
        up = {e.upper() for e in expressed}
        ms = [m for m in ms if any(t.upper() in up for t in re.split(r"[:\-_.]", m.name))]
    ms = [m for m in ms if m.info_content >= min_ic]
    if trim_ic > 0:
        ms = [m.trim(trim_ic) for m in ms]
    if max_len:
        ms = [m for m in ms if m.length <= max_len]
    if cluster_at:
        ms = cluster(ms, cluster_at)
    ms.sort(key=lambda m: -m.info_content)
    ms = ms[:max_motifs] if max_motifs else ms
    _cache_store(key, ms)
    return ms


def build_clusters(
    meme: str | None = None,
    human_only: bool = True,
    cluster_at: float = 0.90,
    max_clusters: int | None = None,
    min_ic: float = 6.0,
    expressed: set[str] | None = None,
    trim_ic: float = 0.0,
    max_len: int | None = None,
) -> list[list[Motif]]:
    """Like :func:`build`, but returns each cluster with ALL of its members.

    A cluster is one binding preference; its members are the alternative PFMs JASPAR
    holds for that preference (different versions of the same factor, and paralogues
    whose matrices are near-identical). Keeping the members lets a planting sampler
    draw a different member per site, which adds variation at the MATRIX level on top
    of the per-instance variation that PWM sampling already provides -- while |V| is
    still counted in clusters, so coverage arithmetic stays honest.

    Returns:
        List of clusters, each a list of Motifs with the highest-IC member first.
        Clusters are ordered by their representative's information content.
    """
    key = "grp_" + _cache_key(
        meme, human_only, cluster_at, max_clusters, min_ic, expressed, trim_ic, max_len
    )
    cached = _cache_load_groups(key)
    if cached is not None:
        return cached

    # Reuse build()'s filtering (and its cache) by asking for no clustering.
    ms = build(
        meme=meme,
        human_only=human_only,
        cluster_at=None,
        max_motifs=None,
        min_ic=min_ic,
        expressed=expressed,
        trim_ic=trim_ic,
        max_len=max_len,
    )
    groups = cluster_groups(ms, cluster_at)
    groups.sort(key=lambda g: -g[0].info_content)
    if max_clusters:
        groups = groups[:max_clusters]
    _cache_store_groups(key, groups)
    return groups


# --- vocabulary cache ---------------------------------------------------------
# Clustering is O(n^2) in the number of motifs, each pair needing a both-strand
# best-offset alignment, so building one vocabulary from human CORE takes minutes.
# Vocabulary source and filters are swept factors, so the same handful of
# configurations get rebuilt repeatedly; cache them keyed on the full parameter set
# (including the MEME file's mtime, so editing the PFM source invalidates the cache).

_CACHE_DIR = Path(
    os.environ.get("MOTIF_VOCAB_CACHE", str(Path.home() / ".cache/albench/motif_vocab"))
)


def _cache_key(
    meme, human_only, cluster_at, max_motifs, min_ic, expressed, trim_ic, max_len
) -> str:
    try:
        stamp = str(int(Path(meme).stat().st_mtime))
    except OSError:
        stamp = "0"
    payload = repr(
        (
            Path(meme).name,
            stamp,
            bool(human_only),
            cluster_at,
            max_motifs,
            min_ic,
            tuple(sorted(expressed)) if expressed else None,
            trim_ic,
            max_len,
        )
    )
    return hashlib.sha1(payload.encode()).hexdigest()[:16]


def _cache_load(key: str) -> list[Motif] | None:
    path = _CACHE_DIR / f"{key}.npz"
    if not path.exists():
        return None
    try:
        z = np.load(path, allow_pickle=False)
        mids = [str(s) for s in z["mids"]]
        names = [str(s) for s in z["names"]]
        flat, lens = z["pwm_flat"], z["lens"]
        out, off = [], 0
        for i in range(int(z["n"])):
            length = int(lens[i])
            out.append(Motif(mids[i], names[i], flat[off : off + length * 4].reshape(length, 4)))
            off += length * 4
        return out
    except Exception:  # a corrupt cache must never break a run
        return None


def _cache_store(key: str, motifs: list[Motif]) -> None:
    try:
        _CACHE_DIR.mkdir(parents=True, exist_ok=True)
        # Must end in .npz: np.savez silently appends the suffix otherwise, and the
        # rename below would then target a file that was never written.
        tmp = _CACHE_DIR / f"{key}.tmp{os.getpid()}.npz"
        np.savez(
            tmp,
            n=len(motifs),
            mids=np.array([m.mid for m in motifs]),
            names=np.array([m.name for m in motifs]),
            lens=np.array([m.length for m in motifs], dtype=np.int32),
            pwm_flat=(np.concatenate([m.pwm.ravel() for m in motifs]) if motifs else np.zeros(0)),
        )
        tmp.replace(_CACHE_DIR / f"{key}.npz")  # atomic, so concurrent jobs are safe
    except Exception:
        pass  # caching is an optimisation, never a requirement


def _cache_load_groups(key: str) -> list[list[Motif]] | None:
    flat = _cache_load(key)
    if flat is None:
        return None
    sizes_path = _CACHE_DIR / f"{key}.sizes.npy"
    if not sizes_path.exists():
        return None
    try:
        sizes = np.load(sizes_path)
        out, off = [], 0
        for s in sizes:
            out.append(flat[off : off + int(s)])
            off += int(s)
        return out
    except Exception:
        return None


def _cache_store_groups(key: str, groups: list[list[Motif]]) -> None:
    try:
        _cache_store(key, [m for g in groups for m in g])
        _CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.save(_CACHE_DIR / f"{key}.sizes.npy", np.array([len(g) for g in groups], dtype=np.int32))
    except Exception:
        pass
