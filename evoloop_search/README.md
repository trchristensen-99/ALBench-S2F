# Running an evoloop architecture search on this project

This directory is **our adapter**, not a copy of evoloop. It holds the four files an evoloop
search folder needs -- the marked base design, the evaluator, the task description the agents
read, and a starting brief -- wired to this repository's own training harness, for the yeast
setting and the human K562 setting.

evoloop itself is obtained separately. [What this is and what it is not](#provenance-and-licence)
says why, and gives the provenance of every piece.

---

## Why run it at all

It is a **second search algorithm on the same problem**, and that is the one axis our
measurements say is worth buying.

Over 126 models above a quality floor, classifying every pair of models by what differs
between them and reading residual correlation against a replicate baseline (lower = more
complementary = more worth ensembling):

| what differs between the two models | Δ residual correlation vs. a replicate |
|---|---|
| loop **shape** (width, depth, elites, prompt framing) | **-0.0005** |
| corpus size, same corpus | **-0.0533** |
| corpus **identity**, size held exactly equal | **-0.2527** |

Loop shape is a spent axis. Running two different **algorithms** over the same corpus is not
the same thing as ablating one algorithm's shape, and it is the only search-side variation
left that has not been measured here. The two loops also differ in a way our own shape
ablations never did: our loop proposes 1,594 distinct ideas across 1,611 models -- it is
effectively 100% new approaches and 0% refinement -- while in the reference search on this
task every one of the top 20 designs was 4 to 12 single-change edits deep from a seed, and
all 26 of its from-scratch attempts were classified `worse` or `no_change`. Refinement is the
half of a search we have never actually run.

Three things that hold whichever loop you run, each of which cost us real GPU time:

- **The honest diversity baseline is a replicate of the same configuration**, not a different
  search cell. Two models from the same cell share a proposer context and an elite lineage,
  and sit **+0.0227 above** independent replicates. We published a false positive by
  comparing against them. Report Δ against the replicate floor.
- **A quality floor is mandatory.** Without one the most "complementary" models are simply
  the unconverged ones, and an ensemble built on that is an ensemble of noise.
- **Lighter students are the priority.** `corr(parameters, validation r) = -0.057` here;
  `corr(parameters, running out of training time) = +0.38`. Our best accuracy-per-parameter
  was 0.9662 at 1.59M parameters against a top score of 0.9729 at 16.2M. Both briefs here
  carry `parameters <= 4000000` for that reason.

---

## Provenance and licence

| piece | what it is | where it comes from | may we redistribute it? |
|---|---|---|---|
| **evoloop** | the search engine: the controller, the agents, the job layer, the CLI | <https://github.com/cameo-db/evoloop>, MIT, © 2026 Peter Koo. Docs: <https://evoloop.readthedocs.io> | not vendored here. It is a separately maintained upstream package; clone it, do not copy a snapshot of it into this repo |
| `adapter/evojob.py` | the evaluator's helper (deadlines, pause, resume) | written into your search folder by `evoloop init`; part of evoloop | not vendored. Let `evoloop init` write it, so it matches the evoloop you installed |
| **this directory** | base designs, evaluators, task descriptions, briefs, a site template | ours | yes; it is part of this repository |
| the eval panel, corpora, oracle labels | data | DREAM 2022, Zenodo 10633252 (yeast); Gosai 2024 (human) | build them yourself; `albench doctor` says how |
| the five EvoLoop teacher models and three distilled students at test 3-cell Pearson 0.9094-0.9127 | trained weights from the PI's own search | a shared folder on the CSHL filesystem | **no.** They are not ours to pass on, they are human K562/HepG2/SK-N-SH, and they are not needed to run a search. Ask Peter Koo directly if you want them |

A note on the name: **the package called `evoloop` on PyPI is a different project.** Install
from the GitHub repository above, not from PyPI.

---

## Install, once

```bash
git clone https://github.com/cameo-db/evoloop.git
cd evoloop && python -m pip install -e .          # add '[anthropic]' to call the API directly
```

Check it works with evoloop's own built-in example, which trains small classifiers on a toy
dataset in about half a minute, with no API key and no GPU:

```bash
evoloop example demo
evoloop brief demo --confirm "Your Name"
evoloop run demo --name first
evoloop leaderboard demo --name first
```

If that produces a leaderboard, evoloop is installed correctly and anything that fails later
is our adapter, your data or your scheduler -- which is worth knowing before you spend a GPU
hour finding out.

---

## Set up the yeast search

```bash
ALB=/path/to/ALBench-S2F                 # your checkout of this repository

# 1. A search folder. --source brings in base/model.py; init also writes adapter/evojob.py.
evoloop init yeast-arch --source "$ALB/evoloop_search/yeast/base"

# 2. Our evaluator, task description and starting brief, on top of the template.
cp "$ALB/evoloop_search/yeast/adapter/run.py" yeast-arch/adapter/run.py
cp "$ALB/evoloop_search/yeast/task.md"        yeast-arch/task.md
cp "$ALB/evoloop_search/yeast/brief.yaml"     yeast-arch/brief.yaml

# 3. Your machine. Detection submits nothing; it only asks the scheduler.
evoloop site --detect --write ~/.config/evoloop/site.yaml
#   then edit it: evoloop_search/site.example.yaml is the commented template, and
#   scratchpad/nov25/evoloop_site.yaml is our own filled-in one as a worked example
#   (every path in that file is on a filesystem you cannot reach -- read it, do not copy it).

# 4. Where the data is. These go in the site file's `setup:` lines so every job gets them.
export ALBENCH_REPO="$ALB"
# The DEFAULT is the two-condition glucose/glycerol corpus, because that is the setting the
# real experiments run in. The two files must agree on label-column count -- a two-condition
# corpus with the single-condition validation set is refused by name, which is the bug this
# pairing had until 2026-12-24. For a single-condition run use random_d600000.npz with
# val_dream20k.npz instead; both are supported.
export EVO_CORPUS="$ALB/outputs/yeast_corpus/pair_GluGly_d600000.npz"
export EVO_VAL="$ALB/outputs/yeast_corpus/val_glugly20k.npz"

# Both files must also come from the same LABEL SOURCE -- measured de Boer / DREAM values,
# or the ye43 oracle's predictions. The pair above is measured on both sides, which is what
# a yeast architecture search trains on by default (docs/YEAST_HANDOFF.md, start-here).
# EVO_MIXED_LABEL_SOURCES=1 allows the one legitimate mix, an oracle-labelled pool against
# the measured validation set, and stamps every artefact mixed(train=...,val=...).
# EVO_LOSS_STANDARDIZE defaults to `auto`, the same as the architecture loop's
# --loss_standardize, so the two loops differ in their ALGORITHM and not in their loss --
# which is the one thing running a second loop is bought for. Set it to `off` only to match
# a run from before 2026-12-24.

# 5. Answer what is left, read the plan, confirm.
evoloop setup yeast-arch
evoloop plan  yeast-arch                 # read the warnings and the cost estimate
evoloop brief yeast-arch --confirm "Your Name"
```

Three fields in `brief.yaml` are deliberately empty and `evoloop setup` will ask for them:
`evaluation.noise` (**measure it** -- replicate runs that differ only in seed; our 0.008 is a
human number and does not transfer), `compute.*` (your machine) and `agents.backend`.

### Then dry-run it, free

```bash
evoloop check yeast-arch                 # trains the unchanged base design once, and checks
                                         # that it stops and resumes when asked. On the YEAST
                                         # evaluator it will report that it did NOT resume:
                                         # that is expected, see the limitations below.
evoloop brief yeast-arch --answer agents.backend=stub --answer budget.evaluations=4 \
                         --confirm "Your Name"
evoloop run yeast-arch --name dry
```

Scripted proposals, a tiny budget, no agent calls and therefore no dollars. If four designs
train and a report appears, set the real backend and budget, confirm again, and run for real.

### The human K562 search

Identical, with `evoloop_search/k562` in place of `evoloop_search/yeast`, and in place of
`EVO_CORPUS`/`EVO_VAL`:

```bash
export EVO_POOL="$ALB/outputs/grid_pools/k562_nested/genomic_d10000.npz"  # as --reservoir_cache
export EVO_D=10000                  # rows drawn from it, as --D; unset = the whole pool
export EVO_CELL_DIR=/path/to/one/directory   # the loop-format artefacts for the WHOLE run
```

There is no `EVO_VAL` and no validation knob: validation is real chr19/21/X, resolved by the
same loader our loop calls, and the same rows for every design and every model the study has
trained. That is what makes the two searches comparable at all, and it is why the K562
evaluator no longer carves 10% of the training pool at random -- that branch put a model's
own training chromosomes in its validation set.

The number of output conditions follows the pool. On the two-condition corpus our loop is
searching (K562 + HepG2) the base design's head sizes itself from `EVO_N_OUT`, which the
evaluator sets; a design whose width does not match is a rejected proposal, not a crash
twenty GPU-minutes in.

---

## What the evaluators do, and what they do not

Both call **this repository's own trainer**, not a trainer of their own: the yeast one calls
`albench.yeast.harness.train_student`, the K562 one calls
`albench.arch_search.arch_autoresearch.train_one`. That is the whole point. If evoloop trained
its designs differently from our loop, a difference between the two results would be a
difference between harnesses -- different augmentation, different schedule, different early
stopping -- and nothing could be attributed to the search. Because the harness is shared, the
input standard, the augmentation, the label provenance and the artefact layout are shared too,
and `scratchpad/dec23/ar195_*.py` read an evoloop run and one of our loop's cells side by side
with no conversion step.

Both hide every held-out number from the agents, under `diagnostics.hidden`. evoloop stores
those and never shows them to a writer; otherwise the search fits the test sets through the
agents' reading of the leaderboard.

Two limitations, stated rather than discovered:

- **The yeast evaluator does not resume.** `train_student` keeps no checkpoint, so a job
  killed mid-training is lost work, not paused work. Give yeast jobs a time limit that fits a
  whole run, and do not put the yeast search on a preemptible queue. The K562 evaluator does
  resume (`train_one` checkpoints every epoch), so there a short limit is the better choice --
  it starts sooner on a busy cluster.
- **The yeast allowance replaces the schedule, it does not cap it.** `evaluation.allowance`
  becomes the recipe's epoch count. A one-cycle schedule only anneals in its last third, so a
  150-epoch schedule stopped at 40 is not a 40-epoch run, it is a truncated one, and the two
  are not comparable. If you want shorter runs, shorten the allowance; do not cap the clock.

### The two-condition yeast corpus

`outputs/yeast_corpus/pair_GluGly_d600000.npz` has two label columns. The evaluator checks the
design's output width against the corpus up front and rejects a mismatch as a bad proposal
rather than crashing twenty GPU-minutes into training -- but `base/model.py` ends in a
single-output head, so edit that head to two outputs before starting a two-condition search.

---

## Reading the result

`evoloop leaderboard`, `evoloop status` and the run's `report.md` are evoloop's own view. The
run also writes `study.json` in CAMEO's format, which `albench/arch_search/cameo.py` reads and
writes for our loop's runs too, so the two searches can be put in one table.

For the comparison that matters -- whether the two searches produce models that fail
differently -- use our tools on the artefacts. The **yeast** evaluator writes the bench33
layout (`r00_menu_000.npz`, `r00_menu_000_meta.json`, `labels.npz`) into each design's output
directory, which evoloop puts at `<search>/runs/<name>/out/R<N>/`, so:

```bash
A=scratchpad/dec23
R='yeast-arch/runs/<name>/out/R*'
python $A/ar195_truncation.py "$R"     # who ran out of clock; parameters vs. r
python $A/ar195_axes.py       "$R" --min_r <your floor>
python $A/ar195_diversity.py  "$R"     # ensemble value, against the REPLICATE floor
```

The **K562** evaluator writes our loop's own layout instead -- `r00_arch_NNN.npz`,
`r00_arch_NNN_meta.json` and one `labels.npz` -- into the single directory named by
`EVO_CELL_DIR`, so one evoloop run is one *cell* in our vocabulary and the same three scripts
read it beside our loop's cells with no conversion:

```bash
python $A/ar195_diversity.py "$EVO_CELL_DIR" "$OURS/w1x8_*" --min_r <your floor>
```

Two things that decide whether that comparison means anything:

- **The baseline is a replicate, not another cell.** Two models from one search share a
  proposer context and an elite lineage and sit +0.0227 above independent replicates. Run the
  evoloop arm twice at the same settings, or compare against our loop's `*_rep*` cells, and
  read every between-search difference against that floor.
- **Apply the quality floor first.** `--min_r` is not decoration: without it the most
  "complementary" models are the unconverged ones, which `ar195_truncation.py` will show you.

`ar195_verify.py` is not in that list on purpose: it checks the human input standard
(`wide`, `ctx_F`, `seq_len`) and will flag a yeast cell for being correctly yeast. Use
`scratchpad/dec24/yd203_check.py` for the yeast-side assertions instead.
