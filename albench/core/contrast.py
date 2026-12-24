"""The two-condition contrast endpoint: how much of the between-condition difference a
model actually recovers.

WHY THIS AND NOT A CORRELATION. A multi-condition library is bought for the DIFFERENCE
between the conditions, so the quantity to score is the difference, and the score has to be
in ABSOLUTE units: ``r2_diff * var(diff)``, the variance of the true difference that the
model recovers. A normalised score -- ``r_diff`` on its own, or a ratio against the level --
rewards the pair whose differences are smallest, because an easy pair of nearly identical
conditions has a difference that is almost all noise and a correlation that is easy to make
look respectable on what is left. Choosing on the ratio is how a pair with a quarter of the
signal wins.

This is the number glucose/glycerol was chosen on: r 0.776 between conditions and 1.433
recoverable contrast, against complex/defined's r 0.978 and 0.248 -- 5.8x the signal. See
docs/YEAST_HANDOFF.md §2.2.

ONE MEASURED TRAP, worth knowing before reading an output of this module. In `outputs/yl151`
a two-head model's difference output had a POSITIVE r and a NEGATIVE variance explained on
every pair: the head ranked correctly and scaled wrongly. An MSE averaged over outputs is
dominated by the largest-spread output, and var(level) is roughly twice var(diff) here, so
the difference head barely leaves its initialisation. That is why ``r2_from_corr`` and
``r2_explained`` are both reported and why they are not the same number: the first is
``r_diff**2`` (ranking only, scale-free, what a correlation sees) and the second is
1 - SSE/SST (ranking AND scale, which a miscalibrated head fails). Clearing the gap between
them is what distinguishes a loss that changed the learning from one that only rescaled the
output.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def pearson(a, b) -> float:
    """Pearson r over finite pairs; nan rather than an exception on a degenerate input."""
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    if a.shape != b.shape:
        raise ValueError(f"pearson() got {a.shape} against {b.shape}")
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3 or a[m].std() == 0 or b[m].std() == 0:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def contrast_metrics(pred, true, cols: tuple[int, int] = (0, 1)) -> dict[str, Any]:
    """Score the between-condition difference of a multi-condition prediction.

    ``pred`` and ``true`` are both (N, C) with C >= 2. The difference is
    ``col[cols[0]] - col[cols[1]]`` on each side.

    Returns, all floats:

    ``r_diff``            Pearson r of predicted against true difference.
    ``r2_from_corr``      ``r_diff ** 2`` -- scale-free, what a correlation sees.
    ``var_diff``          variance of the TRUE difference. A property of the data, not the
                          model; reported so the recovered figure can be read against its
                          ceiling and so two corpora can be compared at matched signal.
    ``recovered``         ``r2_from_corr * var_diff`` -- THE endpoint. Absolute recovered
                          variance, in the label's own squared units.
    ``r2_explained``      ``1 - SSE/SST`` on the difference. Punishes a head that ranks
                          correctly and scales wrongly, which ``r2_from_corr`` does not.
    ``recovered_explained``  ``r2_explained * var_diff``, the same endpoint computed from
                          the stricter r2. Can be negative, and when it is, the model's
                          difference output is worse than predicting the mean difference.
    ``slope``             least-squares slope of true difference on predicted difference.
                          1.0 is calibrated; the yl151 failure showed up here first.
    """
    p = np.asarray(pred, np.float64)
    t = np.asarray(true, np.float64)
    if p.ndim != 2 or t.ndim != 2:
        raise ValueError(f"contrast_metrics() needs (N,C) arrays, got {p.shape} and {t.shape}")
    if p.shape != t.shape:
        raise ValueError(f"contrast_metrics() got {p.shape} against {t.shape}")
    i, j = cols
    if max(i, j) >= p.shape[1]:
        raise ValueError(f"columns {cols} out of range for {p.shape[1]} condition(s)")
    dp = p[:, i] - p[:, j]
    dt = t[:, i] - t[:, j]
    m = np.isfinite(dp) & np.isfinite(dt)
    dp, dt = dp[m], dt[m]
    var = float(np.var(dt)) if dt.size else float("nan")
    r = pearson(dp, dt)
    sse = float(np.sum((dt - dp) ** 2)) if dt.size else float("nan")
    sst = float(np.sum((dt - np.mean(dt)) ** 2)) if dt.size else float("nan")
    r2e = float("nan") if not np.isfinite(sst) or sst == 0 else 1.0 - sse / sst
    slope = float("nan")
    if dp.size and dp.std() > 0:
        slope = float(np.polyfit(dp, dt, 1)[0])
    r2c = float(r * r) if np.isfinite(r) else float("nan")
    return {
        "n": int(dp.size),
        "columns": [int(i), int(j)],
        "r_diff": r,
        "r2_from_corr": r2c,
        "var_diff": var,
        "recovered": r2c * var if np.isfinite(r2c) and np.isfinite(var) else float("nan"),
        "r2_explained": r2e,
        "recovered_explained": (
            r2e * var if np.isfinite(r2e) and np.isfinite(var) else float("nan")
        ),
        "slope": slope,
    }


def format_contrast(c: dict[str, Any]) -> str:
    """One line, for a log or a leaderboard."""
    return (
        f"r_diff {c['r_diff']:.4f} recovered {c['recovered']:.4f} "
        f"(= r2 {c['r2_from_corr']:.4f} x var {c['var_diff']:.4f}); "
        f"r2_explained {c['r2_explained']:.4f} slope {c['slope']:.3f}"
    )
