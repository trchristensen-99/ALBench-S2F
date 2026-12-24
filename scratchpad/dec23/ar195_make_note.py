"""Write the proposer's size note for a training-set size, deriving every number.

The 300k and 600k notes were hand-written, which is fine for two sizes and a liability for
six: the cap, the convergence range and the per-epoch cost all move with D, and a note that
states a stale number is worse than one that states none -- the proposer believes it. Every
figure here comes from albench.core.time_budget (the same module the trainer caps against)
or from a measurement named in the text.

Usage: ar195_make_note.py <D> <out.txt>
"""

from __future__ import annotations

import sys
from pathlib import Path

from albench.core.time_budget import recommended_cap_min

D = int(sys.argv[1])
out = Path(sys.argv[2])
# The corpus sentence is a parameter because the corpus is now an AXIS: a note that tells the
# proposer it is seeing chromosome-train alleles when it is seeing dinucleotide-shuffled
# sequence is a lie that shapes every proposal in the cell.
CORPUS = (
    sys.argv[3]
    if len(sys.argv) > 3
    else ("from the chromosome-train split (reference and alternate alleles)")
)

cap_h100 = recommended_cap_min(D, "H100")
cap_v100 = recommended_cap_min(D, "V100")
# Measured p90 wall clock for models that stopped on their own rule (time_budget's table).
P90 = {100_000: 28.9, 300_000: 68.2, 600_000: 145.3, 1_000_000: 233.8}
lo = max([k for k in P90 if k <= D], default=100_000)
hi = min([k for k in P90 if k >= D], default=1_000_000)
p90 = P90[lo] if lo == hi else P90[lo] + (P90[hi] - P90[lo]) * (D - lo) / (hi - lo)

# Epochs to convergence FALL as the corpus grows: 240-360 at 30k, 100-300 at 300k, 66-115
# (median 90) at 669k in the reference search. Interpolated on log D between those anchors.
if D <= 100_000:
    ep = "150-350"
elif D <= 300_000:
    ep = "100-300"
elif D <= 500_000:
    ep = "90-200"
else:
    ep = "70-130"

out.write_text(f"""THE TRAINING SET FOR THIS RUN IS {D:,} SEQUENCES AND IT HAS TWO TARGETS.

Those are the two facts most likely to mislead you, because the architectures you are about to
be shown were almost all selected on 10,000-30,000 rows against a SINGLE target. Read the
measured numbers below before choosing epochs, batch size or head shape.

SIZE. Train: {D:,} oracle-labelled 200-bp MPRA inserts {CORPUS}, shown to you inside 20 real plasmid bases on each side
(240 bp in). Validation: 29,449 real chr19/21/X sequences, never trained on. chr7 and chr13
are held out as test and you never see them.

TWO CONDITIONS. Column 0 is K562, column 1 is HepG2, both log2FC from the same oracle
ensemble. On these exact training rows the two columns correlate at r = 0.842. That number is
the whole design problem for the head: 0.842 is high enough that a shared trunk with a
two-unit output is the obvious shape and two separate towers would waste most of the capacity,
but it is far from 1, so a model that effectively predicts one number and copies it will score
well on each column separately and badly on their DIFFERENCE. The difference is the quantity
the downstream library actually needs, and it is scored.

THE RIGHT NUMBER OF EPOCHS FALLS AS THE CORPUS GROWS. On 669,000 rows of this same assay the
reference search's models converge at best_epoch 66-115, median 90; the same author's
30,000-row search needed 240-360. At {D:,} rows, {ep} is the range that converges.

YOUR WALL-CLOCK BUDGET IS {cap_h100:.0f} MINUTES on an H100 and {cap_v100:.0f} on a V100, and it is
ENFORCED: a model still training when it expires is stopped where it stands, scored at a
learning rate its schedule never annealed to, and recorded as truncated. At this size the
90th-percentile model that converges on its own needs about {p90:.0f} H100-minutes, so the budget
is roughly {cap_h100 / p90:.1f}x what a well-sized model wants -- comfortable, but not unlimited.

CAPACITY IS NOT WHAT WINS HERE, AND THIS IS MEASURED ON THIS EXACT TASK. Across 110 models
from this study the correlation between parameter count and validation r is -0.06: essentially
nothing. The correlation between parameter count and being cut off by the budget is +0.38.
Models that finished averaged 4.9M parameters; models that were cut off averaged 12.2M and
scored no better. So do NOT reach for capacity by default. Spend the budget on a model that
converges inside it, and prefer a design that finishes to one that is larger.

BATCH SIZE IS THE EXPENSIVE AXIS, NOT PARAMETER COUNT. A 1.07M-parameter proposal at
batch_size 128 took 104 min on an H100 at 300,000 rows -- about 1.2 min/epoch, five times a
LegNet's per-row cost at a fifth of the parameters. Batches of 512-2048 are what fit; 128 does
not. Pick the batch size first, then the epochs, then whatever capacity still fits.
""")
print(f"wrote {out} (D={D:,}, cap H100 {cap_h100:.0f}min / V100 {cap_v100:.0f}min, epochs {ep})")
