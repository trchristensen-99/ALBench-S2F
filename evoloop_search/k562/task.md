# Predicting regulatory activity of 200-bp DNA from a massively parallel reporter assay

## The problem

Each example is a 200-bp candidate regulatory sequence measured in a massively parallel
reporter assay (MPRA) in the K562 human cell line. The measurement is how strongly that
sequence drives transcription. The task is to predict that number from the sequence alone.

Activity is driven by short sequence motifs where transcription factors bind, by how many of
them a sequence carries, by their spacing and orientation relative to each other, and by the
local base composition. Some of this is local and some of it spans the whole 200 bp, so both
short-range and long-range structure carry signal. The relationship is not additive: two
motifs together can do more or less than the sum of each alone.

## The input

`forward(x)` receives `x` of shape `(batch, 4, 240)`, one-hot in ACGT order, float32.

240 and not 200: each insert is shown inside its real plasmid context, 20 real vector bases
on each side. That context is part of what the measurement sees and is worth about 0.07
Pearson r over the bare insert, so it is fixed and not yours to change.

Reverse-complement and window-shift augmentation are applied by the harness, before your
model sees anything, and predictions are averaged over both strands at evaluation. **Do not
implement either**: doing it again inside the model stacks two shifts and corrupts the window.

Output: one value per **condition** measured on that sequence. `N_OUT` in the base design says
how many -- it is set from the corpus, not chosen -- and the final layer must be
`nn.Linear(..., N_OUT)`. With one condition, return `(batch,)` or `(batch, 1)`; with more,
return `(batch, N_OUT)` and do **not** call `.squeeze()`, or a two-column prediction is
broadcast against a two-column target as if it were a column and the whole training run is
wasted. A design whose width does not match the corpus is rejected before it trains.

Where the corpus holds two conditions they are the same 200-bp sequence measured in two human
cell lines, K562 and HepG2. The two are highly correlated, so predicting one number and
copying it into both columns scores deceptively well per column: the quantity that separates
designs is the **difference** between the columns, which is small, and it is reported.

## The score

Pearson correlation between predicted and measured activity, higher is better. Validation is
real held-out chromosomes (chr19, chr21, chrX) -- not a slice of the training pool -- so a
design cannot be selected on sequence it trained on. Several further held-out evaluations are
run on every design and recorded, but they are not shown to you and must not be optimized
against.

The training-set size is stated in the brief and is fixed for every design in this run, so a
design that needs far more data than that will not show its advantage. Every design gets the
same wall-clock budget, scaled to that size and to the GPU it lands on; a design that does not
reach its own stopping rule inside it is recorded as truncated, and truncation is not a
result. Cheaper designs are therefore worth more than their score alone suggests.

## What is known on this task

Measured here, and worth knowing rather than rediscovering:

- **Long schedules matter more than early stopping.** On this data a one-cycle schedule only
  anneals in its last third, so the validation score plateaus in the middle of a run and then
  improves sharply at the end. Stopping on that plateau costs a great deal -- between 0.05 and
  0.18 Pearson r depending on dataset size. If a design needs a short schedule, make it short;
  do not cut a long one.
- **Smaller data wants more regularisation and more epochs**, not less.
- **Weight averaging (EMA) helps where a model overfits**, and the decay is counted in
  optimizer steps: a decay only takes effect after roughly 9/(1-d) of them, so a high value
  does nothing on a short run.
- **Architecture and recipe are not separable.** Transplanting one strong model's recipe onto
  a different architecture has lowered scores by 0.02 to 0.07 here. A design that wants a
  particular recipe should say so.

## What this search is for

The result is a **set** of models that will be averaged, not a single winner. A design that
scores a little below the leader but is wrong on different sequences is worth more than a
near-copy of the leader that scores a little above it. Averaging near-identical models gains
almost nothing.

Convolutional stacks are the familiar choice on this kind of data and they work, but they are
not the only thing that does, and a search that only refines one of them will produce a set
whose members all fail together. Genuinely different approaches worth a slot include
attention over sequence positions, recurrent or state-space models, models with an explicit
motif-scanning layer and a separate combination stage, multi-resolution or pyramid designs,
and models that read the input at more than one scale at once. Changing a width or a depth is
not one of these.
