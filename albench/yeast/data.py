"""Loaders for the yeast corpus, validation set and evaluation panel.

Every loader here does the same two things the human loaders do and that the yeast path
previously did not: it resolves its file through :func:`albench.paths.resolve`, so a missing
file explains how to obtain itself instead of raising a bare ``FileNotFoundError``; and it
checks the label-space stamp, so a corpus labelled by the wrong model cannot be trained on by
accident.

On the stamp. The human guard in ``experiments/scaling_hp_search.load_chr_train_pool`` demands
``oracle_id == "oracle_v3"`` and offers ``HP_ALLOW_UNSTAMPED=1`` as the escape. A yeast corpus
will never carry that stamp, so the documented route for yeast was to switch the guard off --
which also switches off the check that catches a genuinely wrong label space, i.e. exactly the
case the guard exists for. These loaders accept the yeast stamps by name instead
(``albench.yeast.standard.YEAST_LABEL_IDS``) and name the superseded yeast oracle separately,
so nobody has to disable a safety check to do ordinary work.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from albench.paths import resolve
from albench.yeast.standard import (
    CONDITIONS,
    LABEL_SOURCES,
    PANEL_CONDITION,
    PANEL_CONDITION_COLUMN,
    YEAST_LABEL_IDS,
    YEAST_LABEL_PROVENANCE,
    YEAST_SUPERSEDED_LABEL_IDS,
    label_source,
)

__all__ = [
    "DEFAULT_CORPUS_FAMILY",
    "LABEL_SOURCES",
    "PANEL_CLASSES",
    "PANEL_CONDITION",
    "PANEL_CONDITION_COLUMN",
    "PANEL_ROLES",
    "PANEL_ROLE_OF",
    "YeastLabelSourceError",
    "YeastLabelSpaceError",
    "check_label_stamp",
    "default_corpus",
    "default_val_cache",
    "label_source",
    "load_corpus",
    "load_eval_panel",
    "load_validation",
    "panel_summary",
    "run_label_source",
]


class YeastLabelSpaceError(RuntimeError):
    """A corpus/validation/eval file whose labels are not the yeast label space."""


class YeastLabelSourceError(YeastLabelSpaceError):
    """Measured labels and oracle labels in one run, or not the source the run asked for.

    A subclass, so anything that already catches the label-space error catches this too.
    The two sources are both legitimate -- the architecture search trains on the de Boer
    MEASUREMENTS, the in-silico reservoir experiments necessarily train on ORACLE labels
    because a generated sequence has no measurement -- and that is exactly why they must
    not be mixed inside one run, or silently swapped between two runs that are then
    compared. See ``albench.yeast.standard.ARCH_SEARCH_LABEL_SOURCE``.
    """


def _stamp(z) -> str:
    files = getattr(z, "files", [])
    for k in ("label_id", "oracle_id"):
        if k in files:
            return str(z[k])
    return "UNSTAMPED"


def check_label_stamp(z, path) -> str:
    """Raise unless ``z`` carries a current yeast label stamp. Returns the stamp."""
    s = _stamp(z)
    if s in YEAST_LABEL_IDS:
        return s
    if s in YEAST_SUPERSEDED_LABEL_IDS:
        raise YeastLabelSpaceError(
            f"{path} is stamped {s!r}: the superseded yeast oracle (6 folds, every one "
            f"truncated at epoch 6 of 6, reverse-complement channel wired to zero). Its labels "
            f"are not comparable with anything current -- re-label with the ye43 oracle, do not "
            f"re-stamp. Keep it only to reproduce a pre-Nov-23 result."
        )
    if s == "oracle_v3":
        raise YeastLabelSpaceError(
            f"{path} is stamped 'oracle_v3', the HUMAN K562 oracle. Either this is a human pool "
            f"passed to the yeast path, or it is a yeast pool that `scripts/build_pool.py` "
            f"stamped with its default --oracle-id, which is the human oracle's id. The pool's "
            f"`task` field tells them apart. If it is yeast, REBUILD it with "
            f"`--oracle-id yeast_dream_rnn_ye43_10fold` rather than editing the stamp: the "
            f"stamp records which model produced the labels, and correcting the record without "
            f"knowing that is how a wrong label space survives the guard that exists for it."
        )
    raise YeastLabelSpaceError(
        f"{path} has label stamp {s!r}; expected one of {sorted(YEAST_LABEL_IDS)}. A yeast "
        f"corpus is built by scripts/yeast/build_yeast_corpus.py (measured labels) or by "
        f"scripts/build_pool.py --task yeast --oracle dream_rnn --oracle-id dream_rnn_ye43."
    )


def n_label_cols(y) -> int:
    """How many condition columns a label array carries. 1 for a (N,) or (N,1) array."""
    y = np.asarray(y)
    return 1 if y.ndim == 1 else int(y.shape[1])


def default_val_cache(n_cols: int) -> Path:
    """The yeast validation asset that matches a corpus with ``n_cols`` label columns.

    The two-condition (glucose/glycerol) corpus is the study's default, so its validation
    set is the default too. The single-condition DREAM corpora remain supported -- they are
    the right thing for pretraining and for comparison with the published challenge -- and
    they have their own validation set. Picking by COLUMN COUNT rather than by a flag is
    what makes the two refuse each other instead of one silently reshaping into the other:
    the pool decides how many conditions there are, and everything downstream agrees with it
    or says why it cannot.
    """
    if n_cols == 1:
        return Path(resolve("yeast_val_cache"))
    if n_cols == len(CONDITIONS):
        return Path(resolve("yeast_pair_val_cache"))
    raise YeastLabelSpaceError(
        f"no yeast validation set is declared for a corpus with {n_cols} label columns; "
        f"the declared ones are yeast_val_cache (1 column, DREAM 2022 glucose) and "
        f"yeast_pair_val_cache ({len(CONDITIONS)} columns, de Boer {'/'.join(CONDITIONS)}). "
        f"Build one with scripts/yeast/build_yeast_corpus.py and declare it in "
        f"albench/core/paths.py, or pass it explicitly."
    )


#: The default corpus family inside the ``yeast_corpus`` asset. Two measured label columns
#: (glucose, glycerol), because that is the setting the real experiments run in and the only
#: one on which the contrast objective exists at all. Shared by the student harness CLI and
#: by the architecture search so the two cannot drift apart.
DEFAULT_CORPUS_FAMILY = "pair_GluGly"


def default_corpus(D: int, family: str = DEFAULT_CORPUS_FAMILY) -> Path:
    """The built corpus file for ``family`` at size ``D``, inside the ``yeast_corpus`` asset.

    The corpora are nested per family (``{family}_d{D}.npz``), so this is a lookup and not a
    build. A missing file reports how to obtain the asset, as every other path here does.
    """
    p = Path(resolve("yeast_corpus")) / f"{family}_d{D}.npz"
    if not p.exists():
        avail = sorted(q.name for q in p.parent.glob(f"{family}_d*.npz"))
        raise FileNotFoundError(
            f"{p} does not exist. Built sizes of family {family!r}: "
            f"{', '.join(avail) if avail else '(none)'}. Build them with "
            f"`python scripts/yeast/build_yeast_corpus.py --what "
            f"{'pair' if family.startswith('pair') else 'pool'}`."
        )
    return p


def run_label_source(corpus_source: str, val_source: str) -> str:
    """What a run's single ``label_source`` field says, given its two files' sources.

    Equal sources give that source. A deliberate mix -- the case an oracle-labelled pool
    with no oracle-labelled validation set is in -- gives a compound value that no filter
    for ``"measured"`` or ``"oracle"`` will ever match by accident, which is the point.
    """
    if corpus_source == val_source:
        return corpus_source
    return f"mixed(train={corpus_source},val={val_source})"


def _source_or_raise(stamp: str, path) -> str:
    try:
        return label_source(stamp)
    except KeyError as exc:
        raise YeastLabelSourceError(f"{path}: {exc.args[0]}") from None


def load_corpus(
    path: str | Path, D: int | None = None, require_label_source: str | None = None
) -> tuple[list[str], np.ndarray, dict]:
    """Load a yeast corpus (training pool).

    ``D`` takes the first ``D`` rows. Corpora are built nested -- every size is a prefix of
    the next -- so a prefix is the smaller corpus, and a size comparison varies only the
    amount of data. That property is asserted at build time, not here; here it is relied on.

    The returned labels keep their column count: (N,) for a single-condition corpus and
    (N, 2) for the glucose/glycerol pair. ``meta["n_label_cols"]`` is what every caller
    should agree with, rather than assuming one column, because a run whose training labels
    and validation labels disagree on that is the failure this package exists to stop.

    ``require_label_source`` is ``"measured"`` or ``"oracle"`` and refuses a corpus of the
    other kind by name. The architecture search asks for ``"measured"``, because a model
    shape found against real de Boer expression transfers to the oracle landscape and,
    unlike an oracle-labelled corpus, exists in two conditions at all. The in-silico
    reservoir experiments ask for ``"oracle"``, because a generated sequence has no
    measurement. Both are legitimate and neither is comparable with the other, which is why
    the run says which it asked for instead of inferring it afterwards from a filename.
    """
    p = Path(path)
    z = np.load(p, allow_pickle=True)
    stamp = check_label_stamp(z, p)
    src = _source_or_raise(stamp, p)
    if require_label_source is not None and src != require_label_source:
        raise YeastLabelSourceError(
            f"{p} is stamped {stamp!r}, whose labels are {src.upper()}, but this run asked "
            f"for {require_label_source.upper()} labels. The two are not comparable: a "
            f"measured corpus carries the experiment's noise and exists only for sequences "
            f"somebody assayed, an oracle corpus carries the oracle's error and exists for "
            f"anything that can be generated. Pass --label_source {src} to run on this "
            f"corpus and have the artefacts say so, or point the run at a corpus of the "
            f"kind it asked for."
        )
    task = str(z["task"]) if "task" in z.files else "UNKNOWN"
    if task != "yeast":
        raise YeastLabelSpaceError(f"{p} is stamped task={task!r}, not 'yeast'")
    seqs = [str(s) for s in z["sequences"]]
    y = np.asarray(z["oracle_labels"], np.float32)
    if y.ndim == 2 and y.shape[1] == 1:
        y = y[:, 0]
    if len(seqs) != len(y):
        raise ValueError(f"{p}: {len(seqs)} sequences but {len(y)} labels")
    if not np.isfinite(y).all():
        raise ValueError(f"{p}: non-finite labels")
    if D is not None:
        if D > len(seqs):
            raise ValueError(f"{p} holds {len(seqs):,} rows; asked for D={D:,}")
        seqs, y = seqs[:D], y[:D]
    cols = n_label_cols(y)
    meta = {
        "path": str(p),
        "label_id": stamp,
        "label_source": src,
        "label_provenance": YEAST_LABEL_PROVENANCE.get(stamp, ""),
        "n": len(seqs),
        "n_label_cols": cols,
        "conditions": list(CONDITIONS[:cols]) if cols > 1 else [PANEL_CONDITION],
        "source": str(z["source"]) if "source" in z.files else "",
    }
    return seqs, y, meta


def load_validation(
    path: str | Path | None = None,
    train_seqs=None,
    n_cols: int | None = None,
    require_label_source: str | None = None,
):
    """Load the yeast validation set, and refuse one that does not match the training pool.

    Two things are checked, and both of them have already cost this project a week of
    GPU time somewhere:

    *Organism.* The human loop's default validation is human chr19/21/X. A yeast run that
    took it would select models on the wrong organism with nothing in the output saying so.
    ``check_label_stamp`` refuses it by name.

    *Condition count.* ``n_cols`` is the training pool's column count. A two-condition run
    validated against a one-column cache is the shape mismatch that killed multi-condition
    on the human side for a week: training got two label columns, validation returned one,
    and the error named only the validation set's SIZE. It is caught here, up front, with
    both files named -- and the two yeast validation sets are told apart by their column
    count, not by their filename, so a renamed copy cannot defeat it.

    *Label source.* ``require_label_source`` is the training corpus's own source
    (``"measured"`` or ``"oracle"``). A student trained on de Boer measurements and
    early-stopped against oracle predictions -- or the reverse -- is selected on a label
    space it was not trained on, and nothing in the numbers says so: both are yeast, both
    are the right shape, both look fine. Callers pass the corpus's source so the two cannot
    be mixed inside one run.

    With no ``path``, the validation set is the one that matches ``n_cols``
    (:func:`default_val_cache`), which for the study's default two-condition corpus is the
    glucose/glycerol validation set.
    """
    p = Path(path) if path else default_val_cache(n_cols if n_cols is not None else 1)
    z = np.load(p, allow_pickle=True)
    stamp = check_label_stamp(z, p)
    src = _source_or_raise(stamp, p)
    if require_label_source is not None and src != require_label_source:
        raise YeastLabelSourceError(
            f"the training corpus carries {require_label_source.upper()} labels but {p} is "
            f"stamped {stamp!r}, whose labels are {src.upper()}. A student cannot be selected "
            f"on a label space it was not trained on without saying so: the run would "
            f"early-stop and rank designs against a different experiment's numbers and "
            f"report a plausible value for a comparison nobody made. Use a validation set "
            f"from the same label source, or -- if the mix is what you want, which it may "
            f"well be for an oracle-labelled pool that has no oracle-labelled validation "
            f"set -- pass --mixed_label_sources (--allow-mixed-label-sources in "
            f"bench33_yeast.py), which permits it and stamps every artefact "
            f"label_source='mixed(train=...,val=...)' so it can never be read as a pure run."
        )
    seqs = [str(s) for s in z["sequences"]]
    y = np.asarray(z["oracle_labels"], np.float32)
    if y.ndim == 2 and y.shape[1] == 1:
        y = y[:, 0]
    cols = n_label_cols(y)
    if n_cols is not None and cols != n_cols:
        want = "yeast_val_cache" if n_cols == 1 else "yeast_pair_val_cache"
        raise YeastLabelSpaceError(
            f"the training corpus has {n_cols} label column(s) but {p} has {cols}. A student "
            f"cannot be selected on conditions it was not trained on, and a run that does it "
            f"anyway reports a plausible number for a comparison nobody made. Pass the "
            f"matching validation set -- asset {want!r} -- or point the corpus at a pool with "
            f"the columns you want. Build either with "
            f"`python scripts/yeast/build_yeast_corpus.py --what "
            f"{'val' if n_cols == 1 else 'pair'}`."
        )
    n_overlap = 0
    if train_seqs is not None:
        n_overlap = len(set(seqs) & set(str(s) for s in train_seqs))
        if n_overlap:
            raise ValueError(
                f"{p}: {n_overlap:,} validation sequences are also in the training corpus. "
                f"Early stopping on them measures memorisation, not generalisation."
            )
    return (
        seqs,
        y,
        {
            "path": str(p),
            "label_id": stamp,
            "label_source": src,
            "label_provenance": YEAST_LABEL_PROVENANCE.get(stamp, ""),
            "n": len(seqs),
            "n_label_cols": cols,
            "conditions": list(CONDITIONS[:cols]) if cols > 1 else [PANEL_CONDITION],
            "n_train_overlap": 0,
        },
    )


#: The DREAM test classes, in the order the panel reports them.
PANEL_CLASSES = (
    "random",
    "native_genomic",
    "high_expression",
    "low_expression",
    "challenging",
    "snv",
    "motif_perturbation",
    "motif_tiling",
)

#: What each class MEANS, in the human panel's vocabulary, so the two organisms line up.
#:
#: THE IN-DISTRIBUTION AXIS IS INVERTED RELATIVE TO HUMAN, and this is the single most likely
#: misreading for anyone arriving from the human side. In human the training corpus is genomic
#: and random sequence is the extrapolation. **In yeast the training corpus IS random
#: promoters**, so ``random`` is the in-distribution reference -- it plays the role human
#: ``genomic`` plays -- and ``native_genomic`` is the extrapolation. A panel read the human way
#: round reports the easy class as hard and the hard class as easy.
#:
#: Measured on a yeast student trained on 1M rows, which is the profile to expect:
#:
#:     random              0.9147   in-distribution, and the one that saturates
#:     motif_tiling        0.9077
#:     motif_perturbation  0.8984
#:     (all)               0.8869
#:     challenging         0.7950   headroom
#:     native_genomic      0.7530   headroom; this is the EXTRAPOLATION endpoint
#:     low_expression      0.4212   headroom
#:     high_expression     0.1237   does NOT improve with more random training data
#:
#: So ``high_expression`` and ``low_expression`` are where the interesting movement is, and
#: ``random`` is the one that will stop discriminating first. "Motif rearrangement" is the
#: PI's name for the human study's old "designed" category; it is used here so the categories
#: match across organisms.
PANEL_ROLES: dict[str, tuple[str, ...]] = {
    "in_distribution": ("random",),
    "extrapolation": ("native_genomic",),
    "motif_rearrangement": ("motif_tiling", "motif_perturbation"),
    "activity_extremes": ("high_expression", "low_expression"),
    "hard": ("challenging",),
    "variant_effect": ("snv",),
}

#: class -> role, the inverse of PANEL_ROLES.
PANEL_ROLE_OF: dict[str, str] = {c: r for r, cs in PANEL_ROLES.items() for c in cs}


def load_eval_panel(
    path: str | Path | None = None, classes=PANEL_CLASSES, max_per_class: int | None = None
) -> dict[str, tuple[list[str], np.ndarray]]:
    """The yeast evaluation panel: DREAM test sequences by class, with MEASURED labels.

    What it is: the 71,103-sequence DREAM 2022 test set, split by the challenge's own subset
    files (``scripts/build_yeast_eval_classes.py`` produces the class map). Labels are the
    real MAUDE expression values, not an oracle's opinion -- the yeast oracle is scored on
    exactly these, so scoring students on them puts student and oracle on one scale.

    Read ``PANEL_ROLES`` before interpreting any of it: the in-distribution axis is inverted
    relative to human, because the yeast training corpus is random promoters.

    What it is NOT, and the handoff should say so rather than imply otherwise:

    * There is **no out-of-distribution set** matching the human ``ood`` endpoint, which is
      the human study's most discriminating and most variable one. ``native_genomic`` is the
      extrapolation endpoint here, and at n=578 it is small; ``challenging`` and the activity
      extremes are the other places with headroom. None of them is the human ``ood`` set.
    * The classes **overlap** (motif-perturbation references are themselves random sequences),
      so the panel's columns are not independent and their average is not a mean over disjoint
      data.
    * The three paired classes are scored here as plain correlations over all members. The
      quantity those classes exist for is the ref/alt **difference**, which is a separate and
      harder endpoint; ``scripts/analysis/eval_yeast_oracle_by_class.py`` computes it.
    """
    p = Path(path) if path else resolve("yeast_eval_classes")
    z = np.load(p, allow_pickle=True)
    seqs = np.array([str(s) for s in z["sequences"]], dtype=object)
    y = np.asarray(z["labels"], np.float32)
    out: dict[str, tuple[list[str], np.ndarray]] = {}
    for c in classes:
        key = f"cls_{c}"
        if key not in z.files:
            continue
        idx = np.asarray(z[key], np.int64)
        if max_per_class and len(idx) > max_per_class:
            idx = idx[:: max(1, len(idx) // max_per_class)][:max_per_class]
        out[c] = ([str(s) for s in seqs[idx]], y[idx])
    if not out:
        raise ValueError(f"{p} holds none of the requested classes {classes}")
    return out


def panel_summary(panel: dict[str, tuple[list[str], np.ndarray]]) -> dict[str, Any]:
    return {k: {"n": len(v[0]), "label_sd": float(np.std(v[1]))} for k, v in panel.items()}
