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
from albench.yeast.standard import YEAST_LABEL_IDS, YEAST_SUPERSEDED_LABEL_IDS


class YeastLabelSpaceError(RuntimeError):
    """A corpus/validation/eval file whose labels are not the yeast label space."""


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


def load_corpus(path: str | Path, D: int | None = None) -> tuple[list[str], np.ndarray, dict]:
    """Load a yeast corpus (training pool).

    ``D`` takes the first ``D`` rows. Corpora are built nested -- every size is a prefix of
    the next -- so a prefix is the smaller corpus, and a size comparison varies only the
    amount of data. That property is asserted at build time, not here; here it is relied on.
    """
    p = Path(path)
    z = np.load(p, allow_pickle=True)
    stamp = check_label_stamp(z, p)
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
    meta = {
        "path": str(p),
        "label_id": stamp,
        "n": len(seqs),
        "n_label_cols": 1 if y.ndim == 1 else y.shape[1],
        "source": str(z["source"]) if "source" in z.files else "",
    }
    return seqs, y, meta


def load_validation(path: str | Path | None = None, train_seqs=None):
    """Load the yeast validation set, and refuse one that overlaps training.

    The human loop's default validation is human chr19/21/X. A yeast run that forgets
    ``--val_cache`` therefore selects models on the wrong organism, and nothing in the output
    says so. The ``--task yeast`` path makes this argument mandatory; this function is what it
    calls.
    """
    p = Path(path) if path else resolve("yeast_val_cache")
    z = np.load(p, allow_pickle=True)
    stamp = check_label_stamp(z, p)
    seqs = [str(s) for s in z["sequences"]]
    y = np.asarray(z["oracle_labels"], np.float32)
    if y.ndim == 2 and y.shape[1] == 1:
        y = y[:, 0]
    n_overlap = 0
    if train_seqs is not None:
        n_overlap = len(set(seqs) & set(str(s) for s in train_seqs))
        if n_overlap:
            raise ValueError(
                f"{p}: {n_overlap:,} validation sequences are also in the training corpus. "
                f"Early stopping on them measures memorisation, not generalisation."
            )
    return seqs, y, {"path": str(p), "label_id": stamp, "n": len(seqs), "n_train_overlap": 0}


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
