"""A run cut short by the clock must say so in its own metadata.

Six of eight architectures in one cell reached 5-112 epochs of a requested 300 because they
hit the per-model wall-clock cap, and nothing written to disk recorded it: ``epochs_trained``
alone cannot distinguish a design that converged at epoch 60 from one that was guillotined at
epoch 60, so the two were compared against each other as if they were the same kind of
result. These tests pin the three fields that make the difference readable.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from albench.arch_search.arch_autoresearch import train_one  # noqa: E402


def _data():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(192, 4, 32)).astype(np.float32)
    w = rng.normal(size=(4, 32)).astype(np.float32)
    y = (x * w).sum((1, 2)).astype(np.float32)
    return x[:128], ((y - y.mean()) / y.std())[:128], x[128:], ((y - y.mean()) / y.std())[128:]


def _net():
    torch.manual_seed(0)
    return torch.nn.Sequential(
        torch.nn.Conv1d(4, 8, 5, padding=2),
        torch.nn.ReLU(),
        torch.nn.AdaptiveAvgPool1d(1),
        torch.nn.Flatten(),
        torch.nn.Linear(8, 1),
    )


def _cfg(epochs):
    return {
        "optimizer": "adamw",
        "lr": 1e-3,
        "weight_decay": 1e-5,
        "batch_size": 32,
        "epochs": epochs,
        "lr_schedule": "cosine",
        "ema_decay": 0.0,
    }


def _run(epochs, max_sec):
    xtr, ytr, xva, yva = _data()
    return train_one(
        _net(),
        xtr,
        ytr,
        xva,
        yva,
        _cfg(epochs),
        device="cpu",
        max_sec=max_sec,
        log=lambda *_: None,
    )


def test_a_run_stopped_by_the_clock_is_marked_truncated():
    # max_sec=0 makes the cap bite after the first epoch, whatever the machine's speed.
    _, info, _ = _run(epochs=50, max_sec=0)
    assert info["truncated_by_time"] is True
    assert info["stop_reason"] == "time_cap"
    assert info["epochs_requested"] == 50
    # The comparison a reader should never have to reconstruct by hand.
    assert info["epochs_trained"] < info["epochs_requested"]
    assert info["time_cap_s"] == 0


def test_a_run_that_finishes_its_schedule_is_not_marked_truncated():
    _, info, _ = _run(epochs=3, max_sec=10_000)
    assert info["truncated_by_time"] is False
    assert info["epochs_trained"] == info["epochs_requested"] == 3
    assert info["stop_reason"] in {"completed", "early_stop"}


def test_every_finished_run_carries_the_four_truncation_fields():
    """Absent fields read as "ran to completion", so their presence is the contract."""
    _, info, _ = _run(epochs=2, max_sec=10_000)
    for k in ("epochs_requested", "epochs_trained", "time_cap_s", "stop_reason"):
        assert k in info, k
