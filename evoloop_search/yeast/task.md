# Predicting the expression driven by a random yeast promoter

## The problem

Each example is a short synthetic yeast promoter measured in a massively parallel reporter
assay: an 80-bp random region placed at a fixed position in a fixed promoter construct,
expressed in *S. cerevisiae*, with the measurement being how strongly that construct drives
expression. The task is to predict that number from the sequence alone.

Expression is driven by short sequence motifs where transcription factors bind, by how many
of them a construct carries, by their spacing and orientation relative to each other and to
the fixed parts of the promoter, and by the local base composition. Position matters more
here than in a mammalian enhancer assay: the variable region sits at a fixed distance from the
TATA box and the transcription start site, so a motif's distance from the right-hand end of
the window is itself informative. The relationship is not additive -- two motifs together can
do more or less than the sum of each alone.

## The input

`forward(x)` receives `x` of shape `(batch, 4, 150)`, one-hot in ACGT order, float32.

150 and not 80: the variable region is shown inside the real construct, 57 fixed bases on the
5' side and 13 on the 3' side. That is the window the oracle which produced these labels was
trained on, so it is fixed and not yours to change. There is **no window shift**: sliding the
variable region relative to the TATA box is a different construct, not an augmentation.

Reverse-complement augmentation is applied by the harness, before your model sees anything,
and predictions are averaged over both strands at evaluation. **Do not implement it**: doing
it again inside the model double-counts the strand.

Output: one value per sequence, `(batch,)` or `(batch, 1)`.

## The score

Pearson correlation between predicted and measured expression on a held-out validation split,
higher is better. The labels are real measurements, not model predictions. Several further
held-out evaluations are run on every design and recorded, but they are not shown to you and
must not be optimized against.

For scale: the oracle model for this assay reaches 0.9647 on the held-out test set, and a
two-epoch smoke run of a strong published architecture on 30,000 sequences reaches 0.43. A
design is doing something real somewhere between those.

## What is known on this task

Measured on this data and on the closely related mammalian version of it, and worth knowing
rather than rediscovering:

- **Long schedules matter more than early stopping.** A one-cycle schedule only anneals in its
  last third, so the validation score plateaus in the middle of a run and then improves
  sharply at the end. Stopping on that plateau costs a great deal -- between 0.05 and 0.18
  Pearson r. If a design needs a short schedule, make it short; do not cut a long one.
- **Smaller data wants more regularisation and more epochs**, not less.
- **Weight averaging (EMA) helps where a model overfits**, and the decay is counted in
  optimizer steps: a decay only takes effect after roughly 9/(1-d) of them, so a high value
  does nothing on a short run.
- **Architecture and recipe are not separable.** Transplanting one strong model's recipe onto
  a different architecture has lowered scores by 0.02 to 0.07. A design that wants a
  particular recipe should say so, with `TRAIN = {...}` in the model file.
- **Parameters do not buy accuracy here.** Across our wave `corr(parameters, validation r)`
  is **-0.057**, while `corr(parameters, running out of training time)` is **+0.38**. The best
  accuracy-per-parameter we have measured is 0.9662 at 1.59M parameters, against 0.9729 at
  16.2M for the top scorer: four percent of the parameters for 99.3% of the score. A smaller
  design that matches a larger one is the better result, not a consolation.
- **A recurrent model is the published state of the art on this assay**, not a convolutional
  one. Convolutional stacks work, but a search that only refines one of them is refining the
  weaker family.

## What this search is for

The result is a **set** of models that will be averaged, not a single winner. A design that
scores a little below the leader but is wrong on different sequences is worth more than a
near-copy of the leader that scores a little above it. Averaging near-identical models gains
almost nothing.

Genuinely different approaches worth a slot include recurrent and state-space models,
attention over sequence positions, models with an explicit motif-scanning layer and a separate
combination stage, multi-resolution or pyramid designs, models that read the input at more than
one scale at once, and designs that treat position relative to the 3' end as a first-class
input. Changing a width or a depth is not one of these.
