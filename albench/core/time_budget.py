"""How much wall clock one student gets, and why a flat number is the wrong answer.

THE DEFECT. Every trainer in this repo sized its per-model cap as a constant times a
GPU factor::

    cap_min = base_cap_min * (5.0 if "V100" in gpu else 1.0)

The constant does not mention ``D``. It was chosen when the loop ran at D=10k, and the
same number was then used at 100k and 300k, where one epoch costs ten and thirty times
as much. The consequence is on the record: in one arm six of eight architectures reached
5-112 epochs of a requested 300, and -- because ``cap_hit`` was computed by hand and
reported ``False`` -- they were compared against converged models as if they had
converged too. Fixing the sentinel (``albench/core/run_status.py``) makes the truncation
visible; this module stops producing it.

THE SHAPE OF THE ANSWER. Epoch cost is linear in ``D``; the number of epochs a run needs
is nearly flat in D -- measured over 17,326 stored metas, the p90 epoch at which a run
reaches its best val is 51-69 whatever the size. So the need scales almost with the
per-epoch cost, and the fitted exponent is 0.87 rather than the 0.72 the ar2 controller
assumes for its own budget: that estimate was made at the bottom of the size ladder and
is optimistic at the top, which is where the truncation happened.

THE CONSTANTS ARE MEASURED, NOT CHOSEN. ``MINUTES_AT_REFERENCE_D`` is set from the
sec/epoch and epochs-to-best distributions of the study's own stored model metas; see
the commit that introduced this file for the table. Re-measure with
``scripts/analysis/cap_audit.py`` and edit the constant here -- nowhere else.
"""

from __future__ import annotations

#: Training-set size the budget is quoted at.
REFERENCE_D = 100_000

#: Wall-clock minutes one H100-class model gets at ``REFERENCE_D``.
#:
#: MEASURED, 2026-12-22, over 17,326 stored model metas (scripts/analysis/cap_audit.py).
#: Taking only the runs that stopped on their OWN rule -- patience, before the requested
#: epoch -- the p90 run needs p90(epochs) x p90(sec/epoch) minutes:
#:
#:     D        H100     V100      MIG        (minutes for 90% of models to finish)
#:     10k       4.7     16.9     38.8
#:     30k      10.5     33.0     79.4
#:     100k     28.9     90.1    211.9
#:     300k     68.2    193.6        -
#:     600k    145.3        -        -
#:     1M      233.8        -        -
#:
#: Epochs-to-best barely moves with D (p90 is 51-69 everywhere), so the whole scaling is
#: per-epoch cost. 45 min is ~1.6x the measured 100k requirement: enough that the cap
#: does not bind on a healthy model, still tight enough to stop a pathological one.
#: A cap below the requirement does not buy a cheaper experiment, it buys a censored one.
MINUTES_AT_REFERENCE_D = 45.0

#: Net exponent of wall-clock need against D, fitted on the H100 column above
#: (log-log least squares over 10k..1M: 0.871, residuals within 14%).
D_EXPONENT = 0.87

#: Wall clock a GPU class needs relative to an H100, end to end (not FLOPs).
#:
#: Measured in the same table, V100 needs 2.8-3.6x an H100 and a MIG slice 7.3-8.3x.
#:
#: 2026-12-27: THAT RANGE DOES NOT REPRODUCE, and the value below is not the safety margin
#: this comment claims it is. ``scripts/analysis/cap_audit.py`` could not read a single one of
#: the study's metas until it was repaired on this date -- the architecture loop never stamped
#: ``D``, so the audit matched 0 of 682 ar195 models and 0 of 247 y230 ones and exited 0. Run
#: against the repaired reader, at the two sizes where both GPU classes have real counts, the
#: per-epoch ratio is:
#:
#:     D=75,000    H100 22.5 s/epoch   V100 113.0 s/epoch   ->  5.02x
#:     D=300,000   H100 66.2 s/epoch   V100 326.8 s/epoch   ->  4.94x
#:
#: So 5.0 is the measurement, not a margin above it, and the cap is calibrated rather than
#: generous. Two consequences. The 55% truncation in ar195 is NOT a too-small GPU factor; it
#: is ``MINUTES_AT_REFERENCE_D`` -- the same audit puts the p90 V100 need at D=300k at 831 min
#: against the 587 this module recommends. And the end-to-end need ratio (~7.1x at D=300k) is
#: not the per-epoch ratio (4.94x), which it would be if epochs-to-best were GPU-independent.
#:
#: BOTH NUMBERS ARE STILL UNPAIRED: of 665 (architecture, D) combinations in ar195, exactly 3
#: ran on both classes, so neither ratio can separate the hardware from the mix of
#: architectures that happened to land on each class. The paired measurement -- same
#: architecture, same size, same seed, both classes -- is `scratchpad/dec27/tb253_*`. Do not
#: edit the value below from the unpaired numbers above; edit it when that wave reports.
#:
#: The factors below are DELIBERATELY above the measured ratios, and the one direction
#: that matters is which way the error points: a factor that is too small makes the cap
#: too short and produces the silent truncation this module exists to stop, while one
#: that is too large merely lets a model finish early. The same reasoning makes an
#: unrecognised device cost a V100.
GPU_FACTORS: dict[str, float] = {"H100": 1.0, "V100": 5.0, "MIG": 8.0, "other": 5.0}


def gpu_class(gpu: str) -> str:
    """``'NVIDIA H100 NVL'`` -> ``'H100'``. An unrecognised device is costed as a V100.

    Pessimistic on purpose: an unknown device that is actually slow and costed as an
    H100 produces exactly the silent truncation this module exists to stop, whereas one
    that is actually fast and costed as a V100 merely finishes early.
    """
    g = (gpu or "").upper()
    if "V100" in g:
        return "V100"
    if "MIG" in g or "1G.12GB" in g or "2G.24GB" in g:
        return "MIG"
    if "H100" in g or "H200" in g or "A100" in g:
        return "H100"
    return "other"


def recommended_cap_min(D: int, gpu: str) -> float:
    """Minutes a model at this size needs on this GPU to reach its own stopping rule."""
    scale = (max(int(D), 1) / REFERENCE_D) ** D_EXPONENT
    return MINUTES_AT_REFERENCE_D * scale * GPU_FACTORS[gpu_class(gpu)]


def per_model_cap_min(
    D: int,
    gpu: str,
    base_cap_min: float = 0.0,
    *,
    strict: bool = False,
    log=print,
) -> float:
    """The cap a trainer should use.

    ``base_cap_min`` <= 0 asks for the measured budget. A positive value is the caller's
    own H100-equivalent number, kept for command lines that pass one -- but it is RAISED
    to the measured requirement unless ``strict``, because a cap that cannot reach a
    model's stopping rule does not save GPU hours, it spends them on a censored run that
    is then compared against converged ones. ``strict=True`` honours the number as given
    and says in the log what it costs.
    """
    need = recommended_cap_min(D, gpu)
    if base_cap_min and base_cap_min > 0:
        asked = base_cap_min * GPU_FACTORS[gpu_class(gpu)]
        if asked >= need:
            return asked
        if strict:
            log(
                f"  WARNING per-model cap {asked:.0f} min is below the {need:.0f} min that "
                f"D={int(D):,} needs on {gpu_class(gpu)}; --strict_cap given, so models "
                "that run out of clock will be recorded with stop_reason=time_cap and "
                "must not be compared with converged ones.",
                flush=True,
            )
            return asked
        log(
            f"  per-model cap raised {asked:.0f} -> {need:.0f} min: a {asked:.0f} min cap "
            f"cannot reach the stopping rule at D={int(D):,} on {gpu_class(gpu)} (the flat "
            "cap was sized at D=10k and reused unchanged at 100k and 300k, which "
            "truncated 6 of 8 architectures in one arm). Pass --strict_cap to keep it.",
            flush=True,
        )
    return need
