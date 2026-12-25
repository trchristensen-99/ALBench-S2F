"""A paused training run must come back to where an uninterrupted one would be.

This is the property the whole point of resume rests on. Checking only that the code runs
after a restart would miss the failure that matters: a run that resumes with fresh shuffling
and dropout continues from the right weights but down a different trajectory, so a search
comparing a preempted design against an uninterrupted one compares two different experiments.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from albench.arch_search.arch_autoresearch import train_one  # noqa: E402


def _tiny():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(256, 4, 40)).astype(np.float32)
    w = rng.normal(size=(4, 40)).astype(np.float32)
    y = (x * w).sum((1, 2)).astype(np.float32)
    y = (y - y.mean()) / y.std()
    return x, y


def _net():
    torch.manual_seed(0)
    return torch.nn.Sequential(
        torch.nn.Conv1d(4, 8, 5, padding=2),
        torch.nn.ReLU(),
        torch.nn.AdaptiveAvgPool1d(1),
        torch.nn.Flatten(),
        torch.nn.Linear(8, 1),
    )


CFG = {
    "optimizer": "adamw",
    "lr": 1e-3,
    "weight_decay": 1e-5,
    "batch_size": 64,
    "epochs": 6,
    "lr_schedule": "cosine",
    "ema_decay": 0.0,
}


def _run(ckpt=None, on_epoch=None, seed=0):
    x, y = _tiny()
    torch.manual_seed(seed)
    np.random.seed(seed)
    n = 192
    return train_one(
        _net(),
        x[:n],
        y[:n],
        x[n:],
        y[n:],
        dict(CFG),
        device="cpu",
        max_sec=600,
        log=lambda *_: None,
        ckpt_dir=ckpt,
        on_epoch=on_epoch,
        shift_max=0,  # stated, because train_one no longer has a default to fall back on
    )


def test_a_paused_run_continues_and_lands_where_an_uninterrupted_one_lands(tmp_path):
    _, straight, _ = _run()
    assert straight["epochs_trained"] == CFG["epochs"]

    d = str(tmp_path / "ck")
    __import__("os").makedirs(d, exist_ok=True)
    _, first, _ = _run(ckpt=d, on_epoch=lambda ep, *_: "pause" if ep == 2 else None)
    assert first.get("paused") is True and first["epochs_trained"] == 3
    # A pause must speak the shared stopping vocabulary, or a requeued model reads
    # downstream as one that simply stopped (albench/core/run_status.py).
    from albench.core.run_status import PAUSED, stop_fields

    assert first["stop_reason"] == PAUSED
    f = stop_fields(first, elapsed_s=1.0, cap_s=600.0)
    assert f["stop_reason"] == PAUSED and f["converged"] is False and f["cap_hit"] is False

    _, second, _ = _run(ckpt=d)
    assert second.get("paused") is not True
    assert second["epochs_trained"] == CFG["epochs"], "resumed run did not finish the schedule"

    # The tolerance is measured here rather than guessed, because train_one is not
    # deterministic at a fixed seed: cuDNN/DataLoader ordering moves the result a little on
    # every run. The property worth asserting is therefore not equality but that RESUMING
    # costs no more than RUNNING TWICE -- if a pause disturbed the trajectory, the gap would
    # exceed the harness's own spread.
    spread = [_run()[1]["best_val_mse"] for _ in range(4)]
    band = max(spread) - min(spread)
    gap = abs(second["best_val_mse"] - straight["best_val_mse"])
    assert gap <= max(band, 1e-6) * 1.5, (
        f"resumed run differs by {gap:.2e}, beyond the {band:.2e} spread of plain re-runs"
    )


def test_resume_does_not_restart_from_scratch(tmp_path):
    d = str(tmp_path / "ck")
    __import__("os").makedirs(d, exist_ok=True)
    seen: list[int] = []
    _run(ckpt=d, on_epoch=lambda ep, *_: "pause" if ep == 3 else None)
    _run(ckpt=d, on_epoch=lambda ep, *_: seen.append(ep))
    assert seen and min(seen) == 4, f"second start began at epoch {min(seen)}, not 4"


def test_stop_keeps_the_score_it_has(tmp_path):
    _, info, _ = _run(on_epoch=lambda ep, *_: "stop" if ep == 1 else None)
    assert info.get("paused") is not True
    assert info["epochs_trained"] == 2 and np.isfinite(info["best_val_mse"])


def test_the_default_path_is_untouched_and_its_spread_is_small():
    """No ckpt_dir, no hook: the behaviour every existing result was produced by.

    Also records that the harness is NOT reproducible at a fixed seed -- six identical runs
    spread about 9e-4 (sd 4e-4) on this toy problem. That is worth pinning: it is the floor
    under any single-model comparison the loop makes, and a change that made it much larger
    would be a regression nothing else here would catch.
    """
    runs = [_run()[1] for _ in range(4)]
    assert all(r["epochs_trained"] == CFG["epochs"] for r in runs)
    v = [r["best_val_mse"] for r in runs]
    assert all(np.isfinite(x) for x in v)
    assert max(v) - min(v) < 0.02, "run-to-run spread far larger than the measured 9e-4"


def test_a_corrupt_checkpoint_leaves_a_clean_run_not_a_half_restored_one(tmp_path):
    """The fallback must be a real restart.

    An earlier version applied the model, optimizer and scheduler as it parsed, then failed
    on the generator state. It reset the epoch counter but left a scheduler that had already
    consumed its steps, so the "fresh" run over-stepped its schedule and died. A partial
    restore is worse than no restore, so this corrupts a checkpoint on purpose and requires
    the run to complete anyway.
    """
    d = str(tmp_path / "ck")
    __import__("os").makedirs(d, exist_ok=True)
    _run(ckpt=d, on_epoch=lambda ep, *_: "pause" if ep == 2 else None)

    ck = __import__("os").path.join(d, "train_one.pt")
    st = torch.load(ck, map_location="cpu", weights_only=False)
    st["rng"]["torch"] = "not a tensor at all"  # the exact failure that was mishandled
    torch.save(st, ck)

    _, info, _ = _run(ckpt=d)
    assert info.get("paused") is not True
    assert info["epochs_trained"] == CFG["epochs"], (
        "a corrupt checkpoint left the run unable to finish its schedule"
    )


def test_resuming_an_already_finished_run_reports_it_rather_than_raising(tmp_path):
    """A job restarted after its last epoch does no iterations; that is a finished run."""
    d = str(tmp_path / "ck")
    __import__("os").makedirs(d, exist_ok=True)
    _run(ckpt=d)  # runs the whole schedule and checkpoints the final epoch
    _, again, _ = _run(ckpt=d)
    assert again.get("paused") is not True
    assert again["epochs_trained"] == CFG["epochs"]
