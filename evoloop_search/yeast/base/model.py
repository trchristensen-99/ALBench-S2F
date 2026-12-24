"""The design under search: a network mapping one-hot yeast promoter DNA to activity.

The input is the 150 bp DREAM window -- a 57 bp 5' flank, the 80 bp variable region and a
13 bp 3' flank -- at 4 channels (ACGT). That window is what the DREAM-RNN oracle reads, so a
student on any other window is scored against labels produced from a window it never saw.
``albench/yeast/standard.py`` says why each of those numbers is a standard and not a
hyperparameter, including why there is no window shift here and why the channel count is 4
and not the oracle's 6.

Reverse-complement augmentation is applied by the harness, outside this file, and predictions
are averaged over both strands at evaluation. A design must not implement it again.

Only the marked block is rewritten. The file must define a class ``Net`` whose constructor
takes no arguments and whose ``forward(x)`` takes ``(batch, 4, 150)`` and returns ``(batch,)``
or ``(batch, 1)`` -- the same contract every reference architecture in
``albench/arch_search/`` obeys, so a proposal and a reference train identically.

A design may state its own training recipe by defining ``TRAIN = {...}`` at module level
(any of ``batch``, ``epochs``, ``max_lr``, ``wd``, ``patience``). Architecture and recipe are
not separable on this data: transplanting one strong model's recipe onto a different
architecture has cost 0.02 to 0.07 Pearson r here.
"""

from __future__ import annotations

import torch
from torch import nn

SEQ_LEN = 150
IN_CHANNELS = 4


# EVOLVE-BLOCK-START name=architecture kind=structure role=the network mapping sequence to activity
class Net(nn.Module):
    """A plain dilated convolution stack: a starting point, not a recommendation.

    Deliberately ordinary. It is here to give the search a working design to move away from.
    It is not the architecture this task is known to be best served by -- the strongest
    published model on this data is recurrent, not convolutional -- and treating it as the
    thing to refine would turn every design into a variant of one stack.
    """

    def __init__(self) -> None:
        super().__init__()
        ch = 96
        self.stem = nn.Sequential(
            nn.Conv1d(IN_CHANNELS, ch, 7, padding=3),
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
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(self.stem(x))).squeeze(-1)


# EVOLVE-BLOCK-END
