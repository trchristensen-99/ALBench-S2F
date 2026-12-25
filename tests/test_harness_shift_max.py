"""The training loop's own shift follows the task's standard, and cannot be defaulted into.

THE BUG THESE PIN. ``train_one`` read ``AL_SHIFT_MAX`` with a literal default of 10, and the
only place that ever set it was the ``--wide`` branch of ``arch_autoresearch.main()``. Two
live arms never ran that branch and inherited the 10 without anyone choosing it:

* the evoloop K562 adapter calls ``train_one`` directly under ``--export=NONE``, so every
  design got ``WideCrop``'s +-10 over REAL plasmid bases PLUS the loop's +-10 of ZERO
  padding -- up to 20 bases of displacement with up to 10 columns of the 240-bp input
  blanked -- in the arm whose stated purpose is that only the SEARCH differs from ar195;
* every yeast architecture-search model, because ``--task yeast`` sets
  ``flank_ctx = shift_max = -1`` and so ``args.wide`` is False, sliding a 150-bp promoter
  over zeros against ``albench/yeast/standard.py``'s ``SHIFT_MAX = 0``.

Neither showed up in a stamp. So these tests check three things, each of which was false:
the value follows the task, a caller that says nothing gets a refusal rather than a number,
and the value reaches the artefact.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from albench.arch_search.harness_standard import (
    SHIFT_MAX,
    harness_shift_max,
    resolve_shift_max,
)
from albench.core.paths import REPO_ROOT
from albench.yeast.standard import SHIFT_MAX as YEAST_SHIFT_MAX


def test_the_shift_follows_the_task_standard():
    # Human, bare insert: zeros are all there is to shift over, and that is what every
    # pre-context number in the study was produced with.
    assert harness_shift_max(task="k562", wide=False) == SHIFT_MAX == 10
    # Human with the flank-context wrapper: WideCrop is already doing the shifting, over
    # real bases. A second shift here is the stacking bug.
    assert harness_shift_max(task="k562", wide=True) == 0
    # Yeast: read from the yeast standard, not retyped, and 0 either way -- there is no
    # yeast flank to slide over, so a shift pads with zeros and moves the variable region
    # relative to the TATA box.
    assert YEAST_SHIFT_MAX == 0
    assert harness_shift_max(task="yeast", wide=False) == YEAST_SHIFT_MAX
    assert harness_shift_max(task="yeast", wide=True) == YEAST_SHIFT_MAX


def test_an_unset_shift_is_a_refusal_not_a_ten(monkeypatch):
    monkeypatch.delenv("AL_SHIFT_MAX", raising=False)
    with pytest.raises(RuntimeError) as exc:
        resolve_shift_max(None)
    # The refusal has to say how to fix it, or the next caller guesses again.
    assert "AL_SHIFT_MAX" in str(exc.value) and "harness_shift_max" in str(exc.value)
    # An explicit argument wins over the environment, and the environment over nothing.
    monkeypatch.setenv("AL_SHIFT_MAX", "7")
    assert resolve_shift_max(None) == 7
    assert resolve_shift_max(0) == 0


def test_train_one_refuses_rather_than_defaulting(monkeypatch):
    """The guard fires in the first second, not after a GPU-hour of plausible training."""
    pytest.importorskip("torch")
    import numpy as np
    import torch

    from albench.arch_search.arch_autoresearch import train_one

    monkeypatch.delenv("AL_SHIFT_MAX", raising=False)
    x = np.zeros((8, 4, 32), np.float32)
    y = np.zeros(8, np.float32)
    net = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(4 * 32, 1))
    cfg = {
        "optimizer": "adamw",
        "lr": 1e-3,
        "weight_decay": 0.0,
        "batch_size": 4,
        "epochs": 1,
        "lr_schedule": "cosine",
        "ema_decay": 0.0,
    }
    with pytest.raises(RuntimeError, match="AL_SHIFT_MAX"):
        train_one(net, x, y, x, y, cfg, device="cpu", max_sec=5, log=lambda *_: None)


def test_the_evoloop_adapter_sets_and_stamps_the_shift():
    """The adapter bypasses ``main()``, so it must say the value AND write it down.

    A setting that differs between arms and is absent from the stamp is why this was
    invisible for a month: arm1's meta read as ar195's minus the one key that differed.
    """
    src = (REPO_ROOT / "evoloop_search/k562/adapter/run.py").read_text(encoding="utf-8")
    assert 'harness_shift_max(task="k562", wide=True)' in src  # the value is derived
    assert 'os.environ["AL_SHIFT_MAX"] = str(HARNESS_SHIFT)' in src  # and set
    assert "shift_max=HARNESS_SHIFT" in src  # and passed, not left to the environment
    # and stamped: the key is inside the harness tuple the meta is built from.
    tup = src.split('"harness": {', 1)[1].split("}", 1)[0]
    assert '"AL_SHIFT_MAX"' in tup


def test_sample_train_is_deterministic_when_handed_a_generator():
    """EVO_SEED claimed determinism that seeding the global module could not give it."""
    import random

    from albench.arch_search.arch_autoresearch import sample_train

    a = sample_train({}, rng=random.Random(7))
    b = sample_train({}, rng=random.Random(7))
    assert a == b
    assert sample_train({}, rng=random.Random(8)) != a or os.environ.get("AL_RECIPE_MODE")
