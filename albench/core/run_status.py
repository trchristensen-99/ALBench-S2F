"""Why a training run ended, in one vocabulary that writers and readers share.

THE BUG THIS CLOSES. A run that used the full 7200s of a 7200s cap reported
``cap_hit=False``. The test was::

    bool(info.get("epochs_trained", 0) and (time.time() - t0) > cap_min * 60 * 0.98)

``epochs_trained`` is ``None`` when a model-written ``train()`` owns its own loop, and
``None and ...`` is ``None``, so ``bool(...)`` is ``False`` -- "unknown" became "did not
hit the cap". Downstream, ``analyze_oct25c`` classifies anything that is neither
cap-hit nor at the epoch limit as ``stopped_by_patience``, and that reached the Evidence
Ledger as "training is not cut short at any size". Six of eight architectures in one arm
had in fact reached 5-112 of a requested 300 epochs.

THE CONVENTION. ``stop_reason``, a string, is the sentinel. It is written by whoever ran
the epoch loop, because only that code knows:

    ``completed``   ran the full epoch schedule
    ``early_stop``  patience exhausted -- converged
    ``time_cap``    the wall-clock guillotine; the run is CENSORED, not converged
    ``asked_to_stop``  the caller's ``on_epoch`` hook stopped it
    ``paused``      checkpointed on purpose; a requeue will continue it
    ``unknown``     nobody can say -- a model-written ``train()`` owns its loop

``unknown`` is a value, not an absence, and that is the point: a reader must be able to
tell "did not hit the cap" from "nobody knows". Three booleans are derived from it and
written alongside for readers that want one field: ``truncated_by_time``, ``cap_hit``
(its old name, kept so existing analyses keep parsing) and ``converged``. All three are
TRI-STATE -- ``True`` / ``False`` / ``None`` -- and ``None`` means unknown. A reader that
does ``bool(m["cap_hit"])`` turns unknown into False again; count the ``None``s.
"""

from __future__ import annotations

from typing import Any

COMPLETED = "completed"
EARLY_STOP = "early_stop"
TIME_CAP = "time_cap"
ASKED_TO_STOP = "asked_to_stop"
PAUSED = "paused"
UNKNOWN = "unknown"

STOP_REASONS: tuple[str, ...] = (
    COMPLETED,
    EARLY_STOP,
    TIME_CAP,
    ASKED_TO_STOP,
    PAUSED,
    UNKNOWN,
)

#: ``stop_reason`` values that mean the run reached its own stopping criterion.
CONVERGED_REASONS = frozenset({COMPLETED, EARLY_STOP})


def stop_fields(
    info: dict[str, Any] | None,
    *,
    elapsed_s: float,
    cap_s: float,
    epochs_requested: int | None = None,
) -> dict[str, Any]:
    """The status block every trainer writes into a model's meta.

    ``info`` is whatever the training function returned. When it already carries a
    ``stop_reason`` that is taken as authoritative -- the epoch loop knows, and a
    wall-clock comparison at the caller cannot distinguish a run that converged with one
    second to spare from one that was cut off.

    Without a ``stop_reason`` the caller falls back to the clock, but only where the
    clock can decide: ``epochs_trained is None`` means the loop reported nothing, so the
    answer is ``unknown`` and not ``False``.
    """
    info = info or {}
    reason = info.get("stop_reason")
    req = info.get("epochs_requested", epochs_requested)
    ep = info.get("epochs_trained")

    if reason not in STOP_REASONS:
        if info.get("paused"):
            reason = PAUSED
        elif ep is None:
            # No epoch count: a model-written train() ran its own loop, so neither the
            # number of epochs nor the reason it stopped is knowable from here.
            reason = UNKNOWN
        elif cap_s and elapsed_s > cap_s * 0.98:
            # It used essentially the whole budget. Whether its own stopping rule would
            # have fired one epoch later is unknowable, so call it censored: treating a
            # run at 100% of its budget as converged is the error being fixed.
            reason = TIME_CAP
        elif req is not None and ep >= req:
            reason = COMPLETED
        elif req is not None:
            reason = EARLY_STOP
        else:
            reason = UNKNOWN

    truncated = None if reason == UNKNOWN else reason == TIME_CAP
    return {
        "stop_reason": reason,
        "epochs_trained": ep,
        "epochs_requested": req,
        "time_cap_s": info.get("time_cap_s", cap_s),
        "train_time_sec": elapsed_s,
        "truncated_by_time": truncated,
        # Same value under its historical name, so readers written against `cap_hit`
        # keep working -- but now tri-state, so `None` is visible as unknown.
        "cap_hit": truncated,
        "converged": None if reason == UNKNOWN else reason in CONVERGED_REASONS,
    }


def classify(meta: dict[str, Any]) -> str:
    """One bucket per model for a convergence table, including ``unknown``.

    Readers used to compute ``stopped_by_patience = not cap_hit and not at_epoch_limit``,
    which silently absorbed every unknown run into "converged". This never does.
    """
    reason = meta.get("stop_reason")
    if reason in STOP_REASONS:
        return reason
    cap = meta.get("cap_hit")
    if cap is None:
        return UNKNOWN
    if cap:
        return TIME_CAP
    ep, req = meta.get("epochs_trained"), (meta.get("train_config") or {}).get("epochs")
    req = meta.get("epochs_requested", req)
    if ep is None or req is None:
        return UNKNOWN
    return COMPLETED if ep >= req else EARLY_STOP
