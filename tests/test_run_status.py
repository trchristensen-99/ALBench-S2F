"""A time-killed run must be distinguishable from a converged one, and from "unknown".

The defect, verbatim from three writers::

    "cap_hit": bool(info.get("epochs_trained", 0) and (time.time() - t0) > cap_min * 60 * 0.98)

``epochs_trained`` is ``None`` when a model-written ``train()`` owns its own loop, and
``None and <anything>`` is ``None``, so ``bool(...)`` is ``False``. A run that used the
full 7200s of a 7200s cap therefore reported ``cap_hit=False``; ``analyze_oct25c``
classifies anything that is neither cap-hit nor at the epoch limit as
``stopped_by_patience``; and that reached ``build_justification_html`` as "training is
not cut short at any size" -- in an arm where six of eight architectures had reached
5-112 of a requested 300 epochs.
"""

from __future__ import annotations

import pytest

from albench.core import run_status as rs
from albench.core.time_budget import (
    GPU_FACTORS,
    gpu_class,
    per_model_cap_min,
    recommended_cap_min,
)


def _old_cap_hit(info, elapsed, cap):
    """The expression being replaced, kept so the regression is a comparison."""
    return bool(info.get("epochs_trained", 0) and elapsed > cap * 0.98)


def test_the_exact_bug_a_full_budget_run_with_no_epoch_count():
    info = {"epochs_trained": None, "time_cap_s": 7200.0}  # model-written train()
    assert _old_cap_hit(info, 7200.0, 7200.0) is False, "the old expression said False"

    f = rs.stop_fields(info, elapsed_s=7200.0, cap_s=7200.0)
    assert f["stop_reason"] == rs.UNKNOWN
    assert f["cap_hit"] is None, "unknown must not be reported as False"
    assert f["truncated_by_time"] is None and f["converged"] is None
    assert rs.classify(f) == rs.UNKNOWN


def test_a_run_that_used_its_whole_budget_is_censored_not_converged():
    f = rs.stop_fields(
        {"epochs_trained": 112, "epochs_requested": 300}, elapsed_s=7190.0, cap_s=7200.0
    )
    assert f["stop_reason"] == rs.TIME_CAP
    assert f["cap_hit"] is True and f["converged"] is False


def test_patience_and_completion_are_told_apart():
    early = rs.stop_fields(
        {"epochs_trained": 40, "epochs_requested": 300}, elapsed_s=60.0, cap_s=7200.0
    )
    done = rs.stop_fields(
        {"epochs_trained": 300, "epochs_requested": 300}, elapsed_s=60.0, cap_s=7200.0
    )
    assert early["stop_reason"] == rs.EARLY_STOP and early["converged"] is True
    assert done["stop_reason"] == rs.COMPLETED and done["converged"] is True
    assert early["cap_hit"] is False and done["cap_hit"] is False


def test_the_epoch_loop_is_authoritative():
    """Only the loop can tell a run that converged with a second to spare from one cut off."""
    f = rs.stop_fields(
        {"stop_reason": rs.EARLY_STOP, "epochs_trained": 9, "epochs_requested": 300},
        elapsed_s=7199.0,
        cap_s=7200.0,
    )
    assert f["stop_reason"] == rs.EARLY_STOP and f["cap_hit"] is False


def test_a_paused_run_is_neither_finished_nor_failed():
    f = rs.stop_fields({"paused": True, "epochs_trained": 7}, elapsed_s=50.0, cap_s=600.0)
    assert f["stop_reason"] == rs.PAUSED and f["converged"] is False


def test_classify_never_turns_unknown_into_patience():
    """The reader-side half of the same bug."""
    assert rs.classify({"cap_hit": None, "epochs_trained": None}) == rs.UNKNOWN
    assert rs.classify({"epochs_trained": 5, "train_config": {"epochs": 300}}) == rs.UNKNOWN
    assert (
        rs.classify({"cap_hit": False, "epochs_trained": 5, "train_config": {"epochs": 300}})
        == rs.EARLY_STOP
    )


def test_every_reason_is_declared():
    for name in ("COMPLETED", "EARLY_STOP", "TIME_CAP", "ASKED_TO_STOP", "PAUSED", "UNKNOWN"):
        assert getattr(rs, name) in rs.STOP_REASONS


# --- the budget itself ----------------------------------------------------------------


#: The measurement the constants come from (scripts/analysis/cap_audit.py, 2026-12-22,
#: 17,326 model metas): minutes for 90% of H100 runs to reach their own stopping rule.
MEASURED_H100_NEED_MIN = {10_000: 4.7, 30_000: 10.5, 100_000: 28.9, 300_000: 68.2, 1_000_000: 233.8}


@pytest.mark.parametrize("D,need", sorted(MEASURED_H100_NEED_MIN.items()))
def test_the_cap_covers_what_was_measured(D, need):
    """The budget must be at least what a healthy model at this size was seen to need.

    The flat 20-minute H100 cap failed this at every size above 10k; that is why 6 of 8
    architectures in one arm reached 5-112 of a requested 300 epochs.
    """
    got = recommended_cap_min(D, "NVIDIA H100 NVL")
    assert got >= need, f"D={D:,} needs {need} min, cap gives {got:.1f}"
    assert got < 6 * need, f"D={D:,}: a {got:.1f} min cap for a {need} min need is not a guillotine"
    if D >= 100_000:
        assert need > 20.0, (
            f"the old flat 20-minute H100 cap was enough at D={D:,}; if that is true the "
            "truncation had another cause and this fix is aimed at the wrong thing"
        )


def test_the_cap_mentions_D():
    """A flat cap sized at 10k is what truncated 6 of 8 architectures at the top sizes."""
    small = recommended_cap_min(10_000, "NVIDIA H100 NVL")
    big = recommended_cap_min(300_000, "NVIDIA H100 NVL")
    assert big > 5 * small, f"D=300k should need far more than D=10k ({small:.0f} -> {big:.0f})"


@pytest.mark.parametrize(
    "name,cls",
    [
        ("Tesla V100-SXM2-32GB", "V100"),
        ("NVIDIA H100 NVL", "H100"),
        ("NVIDIA H100 NVL MIG 1g.12gb", "MIG"),
        ("some future card", "other"),
    ],
)
def test_gpu_class(name, cls):
    assert gpu_class(name) == cls


def test_a_slower_gpu_gets_more_wall_clock():
    for D in (10_000, 100_000, 300_000):
        h = recommended_cap_min(D, "NVIDIA H100 NVL")
        v = recommended_cap_min(D, "Tesla V100-SXM2-32GB")
        m = recommended_cap_min(D, "NVIDIA H100 NVL MIG 1g.12gb")
        assert v == pytest.approx(h * GPU_FACTORS["V100"])
        assert m > v > h
    assert gpu_class("something new") == "other" and GPU_FACTORS["other"] > 1.0


def test_an_insufficient_cap_is_raised_and_said_so(capsys):
    said = []
    got = per_model_cap_min(300_000, "NVIDIA H100 NVL", 20.0, log=lambda *a, **k: said.append(a[0]))
    assert got == pytest.approx(recommended_cap_min(300_000, "NVIDIA H100 NVL"))
    assert said and "raised" in said[0]


def test_strict_cap_is_honoured_but_warns():
    said = []
    got = per_model_cap_min(
        300_000, "NVIDIA H100 NVL", 20.0, strict=True, log=lambda *a, **k: said.append(a[0])
    )
    assert got == pytest.approx(20.0)
    assert said and "WARNING" in said[0] and "time_cap" in said[0]


def test_a_generous_cap_is_left_alone():
    said = []
    got = per_model_cap_min(10_000, "NVIDIA H100 NVL", 10_000.0, log=lambda *a, **k: said.append(a))
    assert got == pytest.approx(10_000.0) and not said


# --- stop-and-reload: the sbatch side ------------------------------------------------


def test_the_requeue_signal_is_emitted_only_for_commands_that_handle_it():
    """SIGUSR1's default disposition is Term.

    Sending it to a trainer with no handler would KILL jobs that today simply run to the
    wall limit, so the signal and its forwarding trap are opt-in, keyed on the command
    having asked for --requeue.
    """
    import orchestration.dispatcher as d

    gpu = sorted(d.BUDGET)[0][1]
    opted_in = d.sbatch_text(
        {
            "name": "a",
            "cmd": "python -m orchestration.menu_retrain --D 30000 --requeue",
            "out_dir": "o",
        },
        "slow_nice",
        gpu,
    )
    plain = d.sbatch_text(
        {"name": "b", "cmd": "python -m orchestration.menu_retrain --D 30000", "out_dir": "o"},
        "slow_nice",
        gpu,
    )
    assert "--signal=B:USR1@300" in opted_in and "trap " in opted_in
    assert 'kill -USR1 "$CHILD"' in opted_in
    # `wait` returns as soon as the trap runs, so a single wait would exit while the
    # trainer was still checkpointing.
    assert 'while kill -0 "$CHILD"' in opted_in
    assert "USR1" not in plain and "trap " not in plain
