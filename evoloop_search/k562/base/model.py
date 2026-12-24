"""The design under search: a network mapping one-hot DNA to one activity value per condition.

The input is 240 positions: a 200-bp MPRA insert with 20 real plasmid bases on each side.
Reverse-complement and window-shift augmentation are applied by the harness, outside this
file, so a design must not implement them.

`N_OUT` is how many conditions the corpus holds, and it is set by the evaluator from the pool
rather than written here: the corpus our own loop is searching is two-condition (K562 and
HepG2), and a design with a one-value head on it dies on a broadcast error twenty GPU-minutes
into training, which reads as a bad proposal rather than as a mis-sized head. It sits OUTSIDE
the evolved block so an edit to the architecture cannot drop it.

Only the marked block is rewritten. `build_model()` must return a torch Module whose
`forward(x)` takes (batch, 4, 240) and returns (batch,) or (batch, N_OUT).
"""

from __future__ import annotations

import os

import torch
from torch import nn

SEQ_LEN = 240
IN_CHANNELS = 4
N_OUT = int(os.environ.get("EVO_N_OUT", "1"))


# EVOLVE-BLOCK-START name=architecture kind=structure role=the network mapping sequence to activity
class Net(nn.Module):
    """A plain dilated convolution stack: a starting point, not a recommendation.

    Deliberately ordinary. It is here to give the search a working design to move away from,
    and it is not the architecture this task is known to be best served by -- treating it as
    the thing to refine would turn every design into a variant of one stack.
    """

    def __init__(self) -> None:
        super().__init__()
        ch = 96
        self.stem = nn.Sequential(
            nn.Conv1d(IN_CHANNELS, ch, 11, padding=5),
            nn.BatchNorm1d(ch),
            nn.SiLU(),
        )
        blocks = []
        for dilation in (1, 2, 4, 8):
            blocks += [
                nn.Conv1d(ch, ch, 5, padding=2 * dilation, dilation=dilation),
                nn.BatchNorm1d(ch),
                nn.SiLU(),
            ]
        self.body = nn.Sequential(*blocks)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(ch, 64),
            nn.SiLU(),
            nn.Linear(64, N_OUT),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.head(self.body(self.stem(x)))
        # One condition keeps the (batch,) shape every single-output student here returns;
        # more than one must NOT be squeezed, or a (batch,2) prediction is broadcast against
        # a (batch,2) target as if it were a column and the whole run is wasted.
        return out.squeeze(-1) if N_OUT == 1 else out


def build_model() -> nn.Module:
    return Net()


# EVOLVE-BLOCK-END
