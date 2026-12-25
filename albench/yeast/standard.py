"""The yeast student input standard: what every yeast student sees, fixed in one place.

The human analogue is ``albench/arch_search/harness_standard.py`` and the same rule applies
here: this is a standard, not a hyperparameter. Yeast numbers are comparable with each other
only because it is fixed, a proposal cannot change it, and a run that deliberately differs
says so with an explicit flag and is not comparable with the study's numbers.

WHAT IT IS, AND WHY IT IS THIS

A student is shown the sequence exactly as the oracle that labels it reads it. For yeast that
is the 150 bp DREAM window: ``FLANK_5`` (57 bp) + the 80 bp variable region + ``FLANK_3``
(13 bp). The DREAM-RNN oracle was trained on that representation and nothing else, so a
student on a different window is scored against labels produced from a window it never saw.

Three consequences that are not obvious, and each of which has a cheaper-looking alternative
that is wrong:

*The flank is not the human "20 real bases each side" rule.* In human there are hundreds of
real plasmid bases on either side of the insert and the standard spends 20 of them. Here the
whole known construct is 223 bp (``WIDE_FLANK_5`` 54 + 80 + ``WIDE_FLANK_3`` 89); the
flank does not extend, it *runs out*. The 150 bp window is the construct as the DREAM
preprocessing defines it, and widening it means padding, not more real sequence.

*``SHIFT_MAX`` is 0, not 10.* The human standard slides the training window +-10 bases over
real plasmid. Here the variable region sits at a fixed distance from the TATA box and the
TSS; sliding it is not an augmentation, it is a different construct. Real bases exist to
slide over (see ``WIDE_LEN``), so a shift arm is buildable -- it just is not the default and
is not comparable without saying so.

*``CHANNELS`` is 4, not the oracle's 6.* ``data/yeast.py`` encodes six channels: ACGT, a
reverse-complement flag and a singleton flag. At inference the oracle sets both extra
channels to zero for every sequence (``experiments/exp1_1_scaling._load_yeast_dream_oracle``),
and the singleton flag is label-derived, so it must be off at evaluation or it leaks. Two
identically-zero channels carry no information and cost every proposed architecture a shape
mismatch against the ``(N, 4, L)`` contract the proposer is given. Students therefore use
ACGT alone. ``encoding.onehot(..., channels=6)`` exists for anything that must be
bit-compatible with the oracle's encoder, and it writes zeros into both extra channels, which
is what the oracle does.

THE SEVEN-BASE PUZZLE, RECORDED RATHER THAN QUIETLY FIXED

``FLANK_5`` is 57 bp and ends in ``TCG``; the verified real upstream flank (``WIDE_FLANK_5``,
checked against the raw DREAM file for 400,000 rows) is 54 bp and does not. The trailing
``TCG`` comes from the DREAM preprocessing, not from the plasmid. It is kept because the
oracle was trained with it: matching the oracle outranks matching the plasmid, since the
oracle is what produces the labels. Do not "correct" it without re-training the oracle.
"""

from __future__ import annotations

# --- the 150 bp DREAM window (what the oracle reads, and therefore what students read) ---

#: 5' flank of the DREAM 150 bp representation. 57 bp; see the docstring on the final TCG.
FLANK_5 = "GCTAGCAGGAATGATGCAAAAGGTTCCCGATTCGAACTGCATTTTTTTCACATCTCG"
#: 3' flank of the DREAM 150 bp representation. 13 bp.
FLANK_3 = "GGTTACGGCTGTT"
#: The random/variable region every row is normalised to.
VARIABLE_LEN = 80
#: Total student input length.
INPUT_LEN = len(FLANK_5) + VARIABLE_LEN + len(FLANK_3)  # 150
#: ACGT only -- see the docstring. 6 is available on request but is two zero channels.
CHANNELS = 4
#: No shift augmentation by default -- see the docstring.
SHIFT_MAX = 0

# --- what a raw row already carries, so re-attaching a flank cannot duplicate it ---

#: Every raw DREAM / de Boer row starts with these 17 bases ...
ROW_PREFIX = FLANK_5[37:54]
#: ... and ends with these 13.
ROW_SUFFIX = FLANK_3

# --- the real construct, for anything that wants more than the 150 bp window ---

#: Verified real 5' plasmid flank, 54 bp (``data/yeast.py``, 100% of 400,000 sampled rows).
WIDE_FLANK_5 = "GCTAGCAGGAATGATGCAAAAGGTTCCCGATTCGAACTGCATTTTTTTCACATC"
#: Verified real 3' plasmid flank, 89 bp.
WIDE_FLANK_3 = (
    "GGTTACGGCTGTTTCTTAATTAAAAAAAGATAGAAAACATTAGGAGTGTAACACAAGACTTTCGGATCCTGAGCAGGCAAGATAAACGA"
)
#: All the real sequence there is: 54 + 80 + 89. Beyond this, padding is fabrication.
WIDE_LEN = len(WIDE_FLANK_5) + VARIABLE_LEN + len(WIDE_FLANK_3)  # 223

# --- the two conditions the study buys oligos for ---------------------------------------

#: The condition pair, in column order. Column 0 is glucose, column 1 is glycerol, and the
#: order is the one ``pair_GluGly.tsv`` is written in (``sequence<TAB>Glu<TAB>Gly``).
#:
#: WHY THIS PAIR. What the library spends oligos on is the DIFFERENCE between two conditions,
#: so the pair is chosen on the ABSOLUTE contrast recovered, ``r2_diff * var(diff)``, and not
#: on a normalised correlation -- a normalised score picks the pair whose differences are
#: smallest. Measured: glucose/glycerol r 0.776 and 1.433 recoverable contrast, against
#: complex/defined's r 0.978 and 0.248. See docs/YEAST_HANDOFF.md §2.2.
CONDITIONS: tuple[str, ...] = ("glucose", "glycerol")
#: How many label columns a two-condition yeast corpus has.
N_CONDITIONS = len(CONDITIONS)

#: Which condition column the DREAM eval panel's labels correspond to.
#:
#: The panel is the DREAM 2022 test set, measured in glucose (complex medium). A
#: two-condition student predicts (N, 2); scoring it on the panel therefore means scoring
#: column 0 and saying so. Scoring both columns against one condition's labels, or ravelling
#: the prediction, reports a plausible number for a comparison that was never made -- which
#: is the exact failure mode ``albench.arch_search.arch_autoresearch.pear`` was rewritten to
#: refuse. The glycerol column has no panel to be scored against; the validation set is where
#: it is measured.
PANEL_CONDITION = CONDITIONS[0]
PANEL_CONDITION_COLUMN = 0

#: Label-space stamps a yeast corpus may legitimately carry. A pool stamped with anything
#: else is either human (``oracle_v3``) or from the superseded yeast oracle, and the loaders
#: refuse it by name rather than by making the collaborator switch a safety check off.
#:
#: The stamp names the EXPERIMENT the labels came from, not merely "a measurement". Until
#: 2026-12-24 the two-condition corpora were stamped ``dream_measured``, which says Zenodo
#: 10633252; they are de Boer GEO GSE104878, a different library measured in two carbon
#: sources. Stamps are load-bearing here -- they are what a later reader uses to decide
#: whether two corpora are comparable -- so the two measured sources have two stamps.
YEAST_LABEL_IDS = frozenset(
    {
        # The stamp the built yeast pools actually carry (outputs/grid_pools/yeast_raw/*),
        # read off the files rather than guessed: the current 10-fold DREAM-RNN ensemble,
        # ensemble r 0.9647 on the 71,103 held-out DREAM test sequences.
        "yeast_dream_rnn_ye43_10fold",
        "dream_rnn_ye43",  # the shorter spelling, accepted so a rename is not a breakage
        "dream_measured",  # DREAM 2022 single-condition MAUDE measurements
        "deboer_measured",  # de Boer 2020 two-condition (glucose/glycerol) measurements
    }
)

#: stamp -> where those labels came from. Printed by the loaders and written into provenance,
#: so "which experiment produced this number" is answerable from the artefact.
YEAST_LABEL_PROVENANCE: dict[str, str] = {
    "dream_measured": (
        "Random Promoter DREAM Challenge 2022, Zenodo 10633252 (doi:10.5281/zenodo.10633252); "
        "measured MAUDE expression, one condition (glucose/complex medium)"
    ),
    "deboer_measured": (
        "de Boer et al., Nat Biotechnol 38:56-65 (2020), doi:10.1038/s41587-019-0315-8, "
        "NCBI GEO GSE104878; measured expression of the pTpA GPRA library in two carbon "
        "sources, joined on sequence"
    ),
    "yeast_dream_rnn_ye43_10fold": (
        "predictions of the ye43 DREAM-RNN oracle (10 folds x 12 epochs, r 0.9647 on the "
        "71,103 held-out DREAM test sequences)"
    ),
    "dream_rnn_ye43": "as yeast_dream_rnn_ye43_10fold; the shorter spelling",
}

#: Stamps whose labels are MEASURED rather than predicted by a model. A corpus from one of
#: these needs no oracle and carries no oracle's error.
YEAST_MEASURED_LABEL_IDS = frozenset({"dream_measured", "deboer_measured"})
#: Stamps whose labels are an ORACLE's predictions. The complement of the above within
#: ``YEAST_LABEL_IDS``; written out rather than derived so that adding a stamp without
#: classifying it is an error (``label_source`` below) instead of a silent default.
YEAST_ORACLE_LABEL_IDS = frozenset({"yeast_dream_rnn_ye43_10fold", "dream_rnn_ye43"})
#: Stamps that carry two condition columns.
YEAST_TWO_CONDITION_LABEL_IDS = frozenset({"deboer_measured"})

#: The two label SOURCES, as one vocabulary. This is the same stamp vocabulary above, read
#: one level up: every stamp is either a measurement or an oracle's opinion, and that is the
#: distinction a run has to declare and must not mix.
LABEL_SOURCES: tuple[str, ...] = ("measured", "oracle")

#: What an ARCHITECTURE SEARCH trains on by default, and why it is the measurement.
#:
#: The search looks for model shapes, and a shape found against real experimental labels
#: transfers to the oracle-labelled landscape with small but tolerable variance -- small
#: enough that waiting for oracle labelling before searching is not worth the delay. There
#: is also a blocker it removes outright: a GENERATED yeast reservoir cannot be labelled in
#: two conditions at all, because the only competent yeast oracle (ye43 DREAM-RNN) predicts
#: one, so an oracle-labelled search cannot be run on the contrast objective the study is
#: for. The de Boer glucose/glycerol measurements can, today.
#:
#: What this does NOT change: the in-silico experiments -- the reservoir x acquisition
#: comparison, the scaling ladder, anything that needs a label for a sequence nobody
#: measured -- still use ORACLE labels, because a generated sequence has no measurement.
#: So a search result and an in-silico result are not a like-for-like comparison, and the
#: `label_source` stamp on every artefact is how a later reader can tell which is which.
ARCH_SEARCH_LABEL_SOURCE = "measured"

#: stamp -> which of LABEL_SOURCES it is.
YEAST_LABEL_SOURCE_OF: dict[str, str] = {
    **{s: "measured" for s in YEAST_MEASURED_LABEL_IDS},
    **{s: "oracle" for s in YEAST_ORACLE_LABEL_IDS},
}


def label_source(stamp: str) -> str:
    """``"measured"`` or ``"oracle"`` for a current yeast label stamp.

    Raises on a stamp that is not classified, rather than guessing. A new label stamp has to
    be put on one side of this line deliberately: the whole point of the distinction is that
    a run states which kind of label it trained on, and a stamp that quietly defaulted to
    one side would make that statement untrue in exactly the case nobody checked.
    """
    try:
        return YEAST_LABEL_SOURCE_OF[str(stamp)]
    except KeyError:
        raise KeyError(
            f"yeast label stamp {stamp!r} is not classified as measured or oracle. Add it to "
            f"YEAST_MEASURED_LABEL_IDS or YEAST_ORACLE_LABEL_IDS in albench/yeast/standard.py "
            f"-- a run declares which label source it trained on, and an unclassified stamp "
            f"would make that declaration a guess."
        ) from None


#: Stamps that are yeast but must not be used for new work.
YEAST_SUPERSEDED_LABEL_IDS = frozenset(
    {
        # 6 folds, every one stopped at epoch 6 of 6, RC channel wired to zero.
        "dream_rnn_kfold_v2",
    }
)
