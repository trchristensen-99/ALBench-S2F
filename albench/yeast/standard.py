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

#: Label-space stamps a yeast corpus may legitimately carry. A pool stamped with anything
#: else is either human (``oracle_v3``) or from the superseded yeast oracle, and the loaders
#: refuse it by name rather than by making the collaborator switch a safety check off.
YEAST_LABEL_IDS = frozenset(
    {
        # The stamp the built yeast pools actually carry (outputs/grid_pools/yeast_raw/*),
        # read off the files rather than guessed: the current 10-fold DREAM-RNN ensemble,
        # ensemble r 0.9647 on the 71,103 held-out DREAM test sequences.
        "yeast_dream_rnn_ye43_10fold",
        "dream_rnn_ye43",  # the shorter spelling, accepted so a rename is not a breakage
        "dream_measured",  # real MAUDE/FACS measurements, no model in the loop
    }
)
#: Stamps that are yeast but must not be used for new work.
YEAST_SUPERSEDED_LABEL_IDS = frozenset(
    {
        # 6 folds, every one stopped at epoch 6 of 6, RC channel wired to zero.
        "dream_rnn_kfold_v2",
    }
)
