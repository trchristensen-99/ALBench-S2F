"""The student harness standard: what every student sees and how it is augmented, fixed in one place.

Students are shown the 200-bp insert inside its real plasmid context: ``FLANK_CTX`` = 20 real bases on each side (input length ``INPUT_LEN`` = 240), as the oracle that labels every sequence reads it. Training slides the
window by up to +-``SHIFT_MAX`` = 10 bases over the real plasmid sequence; evaluation uses the centred window; reverse-complement predictions are averaged. Measured on 30k genomic training sequences: 20 bases per side
raise a single model's test r by about +0.07 over the bare insert, 12 to 20 bases give the whole gain, 60 to 200 add nothing, and a shift of +-10 beats none or +-30 (see the Evidence Ledger).

This is the default everywhere (library, retraining scripts, AutoResearch loop, prompts). It is a standard, not a hyperparameter: proposals cannot change it, and it changes only when a sweep shows something better
(the context and shift sweeps ``sw38_`` are running); then this file is the one place to edit. An experiment that deliberately differs passes explicit flags (``--flank_ctx``, ``--shift_max``) or ``--no_context``.
"""

from __future__ import annotations

FLANK_CTX = 20
SHIFT_MAX = 10
INSERT_LEN = 200
INPUT_LEN = INSERT_LEN + 2 * FLANK_CTX  # 240, a multiple of 8

#: The environment variable the training loop reads its own shift from.
SHIFT_ENV = "AL_SHIFT_MAX"


def harness_shift_max(*, task: str, wide: bool) -> int:
    """How far the TRAINING LOOP's own zero-padded shift may move the window, for one task.

    There are two shifts in this codebase and only one of them is an augmentation worth
    having. ``flank_context.WideCrop`` slides a wider real-plasmid window, so what enters the
    model is always real sequence; ``arch_autoresearch.shift`` slides the already-cropped
    tensor and fills what it vacates with ZEROS. The second one is correct only on the bare
    200-bp insert path, where there is nothing real to slide over and zeros are what the
    study's older numbers were produced with.

    WHY THIS IS A FUNCTION AND NOT A DEFAULT. Until 2026-12-24 the loop read
    ``AL_SHIFT_MAX`` with a literal default of 10 and only ``main()``'s ``--wide`` branch ever
    set it. Two paths therefore inherited 10 without anyone choosing it:

    * the evoloop K562 adapter, which calls ``train_one`` directly and so never ran that
      branch -- every design got WideCrop's +-10 over real bases PLUS the loop's +-10 of zero
      padding, up to 20 bases of displacement with up to 10 columns of the 240-bp input
      blanked, in the one arm whose stated purpose is that only the search differs;
    * every yeast architecture-search model, because ``--task yeast`` sets
      ``flank_ctx = shift_max = -1`` so ``args.wide`` is False. ``albench/yeast/standard.py``
      says ``SHIFT_MAX`` is 0 and says why: the 150-bp DREAM window has no flank to slide
      over, so a shift pads with zeros and moves the variable region relative to the TATA box
      -- a different construct, not an augmentation.

    So the value follows the task's declared standard, there is one place that decides it,
    and ``train_one`` refuses to guess when nobody has (see ``resolve_shift_max``).
    """
    if str(task).lower() == "yeast":
        # Read, not retyped: the yeast standard owns this number, as this module owns the
        # human one. 0 whether or not a yeast run wraps its model, because there is no
        # yeast flank to slide over either way.
        from albench.yeast.standard import SHIFT_MAX as YEAST_SHIFT_MAX

        return int(YEAST_SHIFT_MAX)
    # Human. With the flank-context wrapper the shifting is already done, on real bases.
    return 0 if wide else int(SHIFT_MAX)


def resolve_shift_max(explicit: int | None = None, *, caller: str = "train_one") -> int:
    """The shift this fit will use, or a refusal naming the two ways to say it.

    Order: an explicit argument wins, then ``AL_SHIFT_MAX``, then NOTHING. There is
    deliberately no fallback value. A default here is indistinguishable, from inside the
    training loop, between "the caller chose 10" and "the caller never thought about it",
    and the second one cost two live arms: a path that bypasses ``main()`` inherited a
    default it never saw, trained plausibly, and wrote a stamp with the one key that
    differed missing. Raising is the only version of this that cannot happen silently.
    """
    import os

    if explicit is not None:
        return int(explicit)
    env = os.environ.get(SHIFT_ENV)
    if env is not None:
        return int(env)
    raise RuntimeError(
        f"{caller}: the training-loop shift is not set. Pass shift_max=..., or set "
        f"{SHIFT_ENV}, from harness_shift_max(task=..., wide=...) in "
        "albench/arch_search/harness_standard.py -- it is the task's standard, not a "
        "number to pick here. 0 whenever flank_context.WideCrop already shifts over real "
        "bases (every --wide human run, every evoloop design) and for yeast "
        "(albench/yeast/standard.py SHIFT_MAX); the human bare-insert path is "
        f"{SHIFT_MAX}. This used to default to {SHIFT_MAX} and that is the bug."
    )
