"""Measure that the training loop's shift is what the task's standard says, from a run's artefacts.

WHY A MEASUREMENT. Every symptom of this bug produced output that ran fine and looked right:
a full leaderboard, plausible scores, and a meta that read as the control arm's. "It runs" is
exactly what it did for a month. So this checks the two things that were false --

  1. the value the TRAINING PATH actually uses (``shift()`` is instrumented and every ``m``
     it is called with is recorded; a stamp can be copied, a call cannot), and
  2. the value the ARTEFACT records (present, and equal to 1) --

and it checks that a caller who says nothing gets a refusal instead of a 10.

Run it under sbatch (``sx240_shift_fix_verify.sbatch``); it needs no GPU and no data assets.
With ``--cell DIR`` it additionally reads every ``*_meta.json`` in a real cell and reports
the stamp, which is the end-to-end check once a relaunched design has finished.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

from albench.arch_search import arch_autoresearch as aa
from albench.arch_search.harness_standard import SHIFT_MAX, harness_shift_max, resolve_shift_max
from albench.core.paths import REPO_ROOT
from albench.yeast.standard import SHIFT_MAX as YEAST_SHIFT_MAX

FAILS: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{(' -- ' + detail) if detail else ''}")
    if not ok:
        FAILS.append(name)


def _cfg(epochs: int = 2) -> dict:
    return {
        "optimizer": "adamw",
        "lr": 1e-3,
        "weight_decay": 0.0,
        "batch_size": 8,
        "epochs": epochs,
        "lr_schedule": "cosine",
        "ema_decay": 0.0,
    }


def _tiny():
    rng = np.random.default_rng(0)
    idx = rng.integers(0, 4, size=(64, 240))
    x = np.zeros((64, 4, 240), np.float32)
    for c in range(4):
        x[:, c, :] = idx == c
    y = (x[:, 0, :].mean(-1) * 5).astype(np.float32)
    return x, y


def train_recording_the_shift(**kw) -> tuple[list[int], dict]:
    """Run the REAL train_one with ``shift`` instrumented; return every m it was handed."""
    import torch

    seen: list[int] = []
    real = aa.shift

    def spy(x, m):
        seen.append(int(m))
        return real(x, m)

    x, y = _tiny()
    net = torch.nn.Sequential(
        torch.nn.Conv1d(4, 8, 5, padding=2),
        torch.nn.ReLU(),
        torch.nn.AdaptiveAvgPool1d(1),
        torch.nn.Flatten(),
        torch.nn.Linear(8, 1),
    )
    aa.shift = spy
    try:
        _m, info, _u = aa.train_one(
            net, x, y, x, y, _cfg(), device="cpu", max_sec=120, log=lambda *_: None, **kw
        )
    finally:
        aa.shift = real
    return seen, info


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", default="", help="a cell directory whose metas to read")
    args = ap.parse_args()

    print("=== 1. the standard says what it should, per task ===")
    check("human bare insert -> 10", harness_shift_max(task="k562", wide=False) == SHIFT_MAX == 10)
    check("human with flank context -> 0", harness_shift_max(task="k562", wide=True) == 0)
    check(
        "yeast -> 0, read from the yeast standard",
        harness_shift_max(task="yeast", wide=False) == YEAST_SHIFT_MAX == 0,
    )

    print("\n=== 2. an unsaid shift is a refusal, not a 10 (the bug's precondition) ===")
    os.environ.pop("AL_SHIFT_MAX", None)
    try:
        resolve_shift_max(None)
        check("resolve_shift_max refuses when nothing is set", False, "it returned a value")
    except RuntimeError as exc:
        check(
            "resolve_shift_max refuses when nothing is set",
            "AL_SHIFT_MAX" in str(exc) and "harness_shift_max" in str(exc),
            "and the message names the fix",
        )
    try:
        train_recording_the_shift()
        check("train_one refuses too", False, "it trained a model with an unstated shift")
    except RuntimeError:
        check("train_one refuses too", True, "and before any epoch runs")

    print("\n=== 3. what the TRAINING PATH actually used (shift() instrumented) ===")
    seen, info = train_recording_the_shift(shift_max=0)
    check(
        "an explicit shift_max=0 reaches every batch",
        bool(seen) and set(seen) == {0},
        f"{len(seen)} calls, values {sorted(set(seen))}",
    )
    check(
        "and the run records it", info.get("shift_max_used") == 0, f"{info.get('shift_max_used')}"
    )
    os.environ["AL_SHIFT_MAX"] = "10"
    try:
        seen10, info10 = train_recording_the_shift()
        check(
            "AL_SHIFT_MAX is still honoured when it is set on purpose",
            set(seen10) == {10} and info10.get("shift_max_used") == 10,
            f"values {sorted(set(seen10))}",
        )
        seen0, _ = train_recording_the_shift(shift_max=0)
        check(
            "an explicit argument beats the environment",
            set(seen0) == {0},
            f"env said 10, the loop used {sorted(set(seen0))}",
        )
    finally:
        os.environ.pop("AL_SHIFT_MAX", None)

    print("\n=== 4. the evoloop adapter sets it, passes it and stamps it ===")
    src = (REPO_ROOT / "evoloop_search/k562/adapter/run.py").read_text(encoding="utf-8")
    check("derives it from the standard", 'harness_shift_max(task="k562", wide=True)' in src)
    check("sets it in the environment", 'os.environ["AL_SHIFT_MAX"] = str(HARNESS_SHIFT)' in src)
    check("passes it to train_one", "shift_max=HARNESS_SHIFT" in src)
    tup = src.split('"harness": {', 1)[1].split("}", 1)[0]
    check("and stamps it", '"AL_SHIFT_MAX"' in tup, "the key whose absence hid the bug")
    check("stamps what the loop used", '"shift_max_used": info.get("shift_max_used")' in src)

    if args.cell:
        print(f"\n=== 5. the artefacts in {args.cell} ===")
        metas = sorted(Path(args.cell).glob("*_meta.json"))
        if not metas:
            check("the cell holds metas", False, "none found yet")
        for p in metas:
            m = json.loads(p.read_text())
            h = m.get("harness") or {}
            stamp, used = h.get("AL_SHIFT_MAX"), m.get("shift_max_used")
            want = 0 if (h.get("flank_ctx") is not None or m.get("task") == "yeast") else None
            ok = stamp is not None and (want is None or int(stamp) == want)
            ok = ok and (used is None or int(used) == int(stamp))
            check(
                p.name,
                bool(ok),
                f"stamp={stamp} used={used} flank_ctx={h.get('flank_ctx')} task={m.get('task')}",
            )

    print(f"\n{'ALL CHECKS PASSED' if not FAILS else 'FAILED: ' + ', '.join(FAILS)}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
