"""Per-condition weights for a multi-condition regression loss.

WHAT THIS IS FOR. A two-condition student is trained with one MSE averaged over its output
columns, so a column with more spread contributes more squared error and therefore more
gradient. The quantity the library is bought for is the DIFFERENCE between the conditions
(``albench.core.contrast``), whose variance is far smaller than either column's: in the
glucose/glycerol pair ``var(glucose) = 17.2``, ``var(glycerol) = 18.1`` and
``var(diff) = 7.77``. An unstandardised loss therefore spends its capacity on whichever
level is largest and under-weights the contrast. In ``outputs/yl151`` the same arithmetic,
with a level head and a difference head whose variances differed ~2x, left the difference
head essentially at its initialisation: positive ``r_diff``, NEGATIVE variance explained.

WHAT IT DOES, AND WHY NOT THE OBVIOUS THING. The obvious implementation is to z-score the
target columns and train on that. It is not what this does, for two reasons that are both
about not breaking things that already work:

* z-scored targets mean the model's output is in z units, so every prediction written to an
  artefact would need decoding on the way out, in several places, in two harnesses -- and a
  prediction array that is silently in different units from the labels beside it is exactly
  the class of bug this repo keeps paying for;
* it changes the magnitude of the loss by ~1/sd, which changes the effective learning rate.
  An A/B of "standardised vs not" would then be confounded by a learning-rate change, and
  the measurement would not say what it claims.

So the weights are **relative**: ``w_c ∝ 1 / var(y_c)``, rescaled so they average to 1. The
loss keeps its overall magnitude (no learning-rate confound) and only the balance BETWEEN
conditions changes; the model still predicts in the labels' own units, so nothing downstream
needs to know. With one output the weight is exactly 1.0 and the loss is bit-identical to
the unweighted one -- which is why turning this on cannot move a single human number.

The variances are measured on the TRAINING pool only. Taking them from the validation set
would leak its scale into training, and taking them per batch would make the weights a
function of the batch order.
"""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["ConditionWeights", "condition_weights"]


class ConditionWeights:
    """Per-condition loss weights, plus the provenance needed to read them back.

    ``applied`` is False for a single-condition run or when standardisation was switched
    off; the weights are then all 1.0 and every arithmetic path is the unweighted one.
    """

    def __init__(self, weights: np.ndarray, var: np.ndarray, mode: str, applied: bool):
        self.weights = np.asarray(weights, np.float64)
        self.var = np.asarray(var, np.float64)
        self.mode = mode
        self.applied = bool(applied)

    @property
    def n_cols(self) -> int:
        return int(self.weights.size)

    def as_meta(self) -> dict[str, Any]:
        """What goes into the run's artefact. Readable without rerunning anything."""
        return {
            "mode": self.mode,
            "applied": self.applied,
            "n_cols": self.n_cols,
            "weights": [float(w) for w in self.weights],
            "train_var": [float(v) for v in self.var],
            "rule": "w_c proportional to 1/var(train col c), rescaled to mean 1",
            "measured_on": "training pool labels",
        }

    def describe(self) -> str:
        if not self.applied:
            return f"loss standardisation: off ({self.mode})"
        return (
            "loss standardisation: per-condition weights "
            + ", ".join(f"{w:.4f}" for w in self.weights)
            + " (1/var of "
            + ", ".join(f"{v:.3f}" for v in self.var)
            + ", mean 1)"
        )

    def torch_weights(self, device=None):
        """The weights as a 1-D torch tensor, or None when they are all 1.0."""
        if not self.applied:
            return None
        import torch

        return torch.as_tensor(self.weights, dtype=torch.float32, device=device)


def condition_weights(y, mode: str = "auto", n_out: int | None = None) -> ConditionWeights:
    """Weights for the loss of a run whose training labels are ``y``.

    ``mode``: ``"auto"`` standardises when there is more than one condition and does nothing
    when there is one (the default, and the only setting that leaves every existing
    single-output number untouched); ``"on"`` always standardises; ``"off"`` never does.

    A column with zero or non-finite variance gets weight 1.0 rather than exploding: a
    constant condition is a data problem to be reported, not a divide-by-zero in a loss.
    """
    y = np.asarray(y, np.float64)
    cols = 1 if y.ndim == 1 else int(y.shape[1])
    if n_out is not None and n_out != cols:
        raise ValueError(f"condition_weights(): labels have {cols} column(s), n_out={n_out}")
    if mode not in ("auto", "on", "off"):
        raise ValueError(f"unknown loss-standardisation mode {mode!r}; use auto, on or off")
    var = np.array(
        [float(np.var(y if y.ndim == 1 else y[:, j])) for j in range(cols)], dtype=np.float64
    )
    want = mode == "on" or (mode == "auto" and cols > 1)
    if not want:
        return ConditionWeights(np.ones(cols), var, mode, applied=False)
    inv = np.where(np.isfinite(var) & (var > 0), 1.0 / np.where(var > 0, var, 1.0), 1.0)
    w = inv / float(np.mean(inv))
    return ConditionWeights(w, var, mode, applied=True)
