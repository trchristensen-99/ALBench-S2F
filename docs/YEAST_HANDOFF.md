# Yeast handoff — architecture search and reservoir × acquisition

**Self-contained.** Written for a collaborator (de Boer lab) and for agents working on their
behalf, with **no access to the originating conversation or to the author's notes**. Everything
needed to understand what we learned, what to run, what to verify, and what is *not* built yet is
below.

Snapshot: **2026-12-24** (fourth revision, after the yeast path was built, run, pointed at the
two-condition target, and then pointed at the *measured* labels with a loss that does not
favour either condition). Job IDs and queue states go stale within hours — every piece of live
state in this document is a command you re-run, never a number you read off the page.

Repo: `https://github.com/trchristensen-99/ALBench-S2F`
Cluster copy (CSHL): `/grid/wsbs/home_norepl/christen/ALBench-S2F`

## Start here, in two commands

```bash
# fork, then:
git remote add upstream https://github.com/trchristensen-99/ALBench-S2F.git
albench doctor                      # which data assets you have; 9 of them are yeast

# one yeast student on the DEFAULT corpus: glucose/glycerol, two measured label columns,
# scored on the DREAM eval panel and on the contrast endpoint. Nothing to pass.
python scripts/yeast/bench33_yeast.py --D 600000 --arch dream_rnn --cfg e150 --seeds 0=123456

# the architecture search on the same corpus (--task yeast is NOT optional)
python -m albench.arch_search.arch_autoresearch --task yeast \
  --D 600000 --out_dir <out> --rounds 12 --per_round 4 \
  --max_params 4000000 --elites 0 --requeue --resume
```

**The default is the two-condition corpus, and that is the whole point.** The library is
bought for the *difference* between two growth conditions, so a student that predicts one
condition cannot be selected on the objective at all. `--reservoir_cache`, `--n_out` and
`--val_cache` are not in the command above because the **pool decides**: with no corpus the
loop takes the measured glucose/glycerol corpus at `--D`, reads its label-column count, and
takes the matching yeast validation set (`val_glugly20k.npz` for two columns,
`val_dream20k.npz` for one). Pass a mismatched pair and it is refused by name, in both
directions, before a GPU is touched.

**The architecture search trains on REAL EXPERIMENTAL LABELS, not on oracle predictions,**
and that is a decision rather than a default that happened. A model shape found against
measured de Boer expression transfers to the oracle-labelled landscape with small but
tolerable variance, and waiting on oracle labelling before searching is not worth the delay.
It also removes a blocker outright: the ye43 oracle predicts **one** condition
([§3.2c](#32-what-is-still-missing--state-this-plainly-do-not-design-around-it-silently)), so
a generated reservoir cannot be labelled in two and an oracle-labelled search cannot be run
on the contrast objective at all — while the measured pair can, today. So `--task yeast`
defaults to `--label_source measured`.

**The in-silico experiments still use oracle labels**, because a generated sequence has no
measurement. A search result and an in-silico result are therefore *not* a like-for-like
comparison, and must not be reported as one. Every artefact carries `label_source`
(`measured`, `oracle`, or `mixed(train=…,val=…)` for a deliberate mix) so which kind of label
produced a number is answerable from the file. Oracle-labelled searches remain supported —
`--label_source oracle` — and a run that mixes the two without saying so is refused: the
corpus must match what the run asked for, the validation set must come from the same source
unless `--mixed_label_sources` is passed, and a second run cannot add models of the other
source to an `--out_dir` that already holds some.

The single-condition DREAM corpora (`random_d*.npz`) are still here and still supported —
they are the right thing for pretraining and for comparing with the published challenge —
but they are **not** the default, and a run on them says so in its artefacts
(`n_out=1`, `label_id=dream_measured`). Add `--family random` to `bench33_yeast.py`, or point
`--reservoir_cache` at one.

> Until 2026-12-24 this block read `random_d600000.npz` with `--val_cache val_dream20k.npz`
> — one label column on both sides. The architecture search it describes therefore optimised
> single-condition students and could not select on the contrast objective at all, because
> **no two-condition yeast validation set existed**. Nothing crashed. If you have a run from
> before that date, check its `n_out` in the meta before comparing it with anything here.

There is a **second, independent architecture search** you can run on the same corpus with the
same trainer: evoloop (open source, MIT, `https://github.com/cameo-db/evoloop`). It is the loop
the strongest models on the human version of this task came out of, and running two different
*algorithms* is the one search-side axis worth buying ([§1.1](#11-loop-shape-does-not-matter-corpus-does)).
`evoloop_search/README.md` is our adapter and its setup; [§4.5](#45-running-both-loops) is what to
run on 4 GPUs versus 40, what each design costs, and what to cut first.

**Data.** The two-condition target — the default — is de Boer et al., *Nat Biotechnol*
38:56–65 (2020), doi:10.1038/s41587-019-0315-8, **NCBI GEO GSE104878**, cluster
`/grid/koo/home/christen/nov25_extra/yeast_deboer/`, stamped **`deboer_measured`**.
Single-condition bulk, validation and test: Random Promoter DREAM Challenge 2022, Zenodo
10633252 (doi:10.5281/zenodo.10633252), cluster
`/grid/wsbs/home_norepl/christen/ALBench-S2F/data/yeast/`, stamped **`dream_measured`**. The
two stamps are not decoration: they are what a later reader uses to decide whether two corpora
are comparable, and until 2026-12-24 the de Boer pair wore the DREAM one. See
[§6](#6-data-where-it-is-and-where-it-came-from) for the file-by-file mapping and the evidence.

**Three things to read before designing anything**, each of which has already cost someone:
[§1](#1-read-this-before-designing-anything) (vary corpus, not loop shape; the baseline is a
replicate), [§2.3](#23-the-eval-panel-and-the-one-thing-that-reads-backwards) (the
in-distribution axis is inverted relative to human) and
[§3.2](#32-what-is-still-missing--state-this-plainly-do-not-design-around-it-silently) (what
is still missing).

---

Read [§1](#1-read-this-before-designing-anything) before designing a search. It is the part that
saves GPU-months; the CLI is the easy part.

---

## 0. What the project is, in six lines

We are choosing what sequences to put on a ~4M-oligo MPRA library, in human (K562/HepG2) and in
yeast. A **reservoir** strategy decides how candidate sequences are generated; an **acquisition**
rule decides which of them to buy. We label candidates with an oracle, train student models on
each resulting corpus, and compare how well the students generalise. The deliverable is a
*training-corpus recommendation* (a mixture, with proportions), not a model.

Two tracks are handed over here:

- **Track A — architecture search on the yeast setting.** Which student architectures to use,
  found by an LLM-driven proposal loop. See [§4](#4-track-a--yeast-architecture-search).
  **The yeast path exists and has been run end to end** — one command, §4.2.
- **Track B — reservoir × acquisition, starting from the full training set.** The registered-report
  regime: start from the full base (300k Gosai genomic in human, 6M random promoters in yeast) and
  add each strategy's sequences on top. See [§5](#5-track-b--reservoir--acquisition-from-the-full-base).

---

## 1. Read this before designing anything

Five results from the human wave. Each cost us real GPU time to learn, and three of them we first
got *wrong*. They constrain how a yeast search should be designed, so they come before the CLI.

### 1.1 Loop shape does not matter. Corpus does.

Measured over 126 models above a 0.95 quality floor, classifying every **pair** of models by what
differs between them and reading residual correlation (lower = more complementary = more worth
ensembling), against the replicate floor:

| what differs between the two models | Δ residual correlation vs. a replicate of the same cell |
|---|---|
| loop shape (width/depth/elites/prompt framing) | **−0.0005** |
| corpus size (D), same corpus | **−0.0533** |
| corpus identity, size held exactly equal | **−0.2527** |

Width, depth, elite count, prompt persona, rounds-vs-per-round: **a spent axis**. Do not buy
loop-shape ablations with yeast GPU time, which is ~10x the human cost per sequence.

**Vary corpus first, size second, loop shape not at all.**
Tool: `scratchpad/dec23/ar195_axes.py <cell-glob> --min_r 0.95`.

### 1.2 The baseline matters more than the effect

Two models from the same search cell share a proposer context and an elite lineage. Within-cell
pairs sit **+0.0227 above** independent replicates of the same configuration. So comparing
*between-cell* residual correlation to *within-cell* manufactures a diversity effect that is not
there — **we did exactly this and reported a false positive.**

The honest floor is a **replicate of the same configuration** (same shape, same corpus, different
seed). Budget those replicate cells into the design from the start; they are not optional
overhead, they are the denominator. Tool: `scratchpad/dec23/ar195_diversity.py`.

### 1.3 A quality floor is mandatory, not hygiene

Without one, the models that look most "complementary" are the unconverged ones — decorrelated by
being *wrong*, not by being *different*. A third of an apparent loop effect was exactly this. Pass
`--min_r` at a level that excludes them (we use 0.95 on validation Pearson for K562; pick the
yeast equivalent from the oracle's own validation distribution, not by copying 0.95).

This interacts with [§1.5](#15-time-caps-must-scale-with-d-and-with-the-gpu): the size axis is
more exposed to truncation than the loop axis, because the cap scales with D but so does per-epoch
cost.

### 1.4 Capacity does not buy accuracy — lighter students are the priority

Across our wave: `corr(params, val_r) = −0.057`, while `corr(params, truncated) = +0.38`. Big
models are not more accurate here; they are more likely to run out of clock.

**Re-measured 2026-12-27 over all 682 ar195 metas, and the censoring was hiding the result
rather than causing it.** The obvious objection to the line above is that it is an artefact:
the big models are the censored ones, so of course they score no better. Removing them makes
the relationship *stronger*, not weaker:

| runs included | n | `corr(params, val_r)` |
|---|---|---|
| all | 682 | **−0.111** |
| only those the clock never touched | 306 | **−0.342** |

Each number is confounded in the opposite direction — conditioning on "finished" selects for
speed, which correlates with size — so read the truth as bracketed by the two. The bracket does
not contain zero and is entirely negative. **Capacity is not merely neutral here, it is
negative, and the earlier −0.057 understated it.** Nothing was retrained to learn this; it
cost no GPU time. Retraining a 30-model sample to uncensor it directly would have cost 300–600
GPU-h (one ar195 model is 9.8 h on a V100 at D=600k), which is why the measurement came first.

Best accuracy-per-parameter in the wave: **0.9662 at 1.59M parameters**, against a tuned-LegNet
reference of **0.9622** and a top scorer of **0.9729 at 16.2M**. Four percent of the parameters for
99.3% of the best score.

**The PI's explicit instruction is that lighter students are the priority.** Set `--max_params`
low rather than high, and report accuracy-per-parameter alongside accuracy.
Tool: `scratchpad/dec23/ar195_truncation.py`.

### 1.5 Time caps must scale with D and with the GPU

A flat per-model wall cap truncated **6 of 8 architectures in one arm** to 5–112 epochs of a
requested 300 — and reported `cap_hit=False`, so they were compared against converged models as if
they had converged. A flat cap also biases the search *against slower architectures*, which is a
search bias, not just lost time.

`albench/core/time_budget.py` does the scaling, from measured constants (17,326 stored model metas):
budget ∝ `D^0.87`, 45 H100-minutes at D=100k, GPU factors H100 1.0 / V100 5.0 / MIG 8.0, and an
**unrecognised device is costed as a V100 on purpose**. Use `per_model_cap_min()`; pass
`--base_cap_min` only if you want a floor, and `--strict_cap` only if you accept censored runs and
will exclude them from comparisons.

**Re-measure for yeast.** The constants are human-K562-measured. Yeast runtime is roughly 10x
mammalian per sequence at the scales we care about, and the yeast ladder starts at 600k. Run
`scripts/analysis/cap_audit.py` over your own yeast metas and edit the constants in
`time_budget.py` — **nowhere else**.

### 1.6 Verify settings from each run's own artefacts, never from the launcher

Every item below was silently wrong at some point, and in each case the launcher printed the right
thing while the run did something else:

| setting | how it was wrong |
|---|---|
| the organism in the prompt | `propose.TASK` was the K562 paragraph for **every** task, so a `--task yeast` run opened "predict … a 200bp **human** DNA sequence … (episomal plasmid MPRA, **K562**)" one paragraph above a `CONTRACT` saying `(batch, 4, 150)`. Fixed 2026-12-24 (`propose.TASK_YEAST`); found by reading `prompts/prompt_r00.txt`, not the code |
| proposer model | `LLM_MODEL` defaulted to a cheaper model for **139 cells** |
| `n_out` vs. validation column count | training got 2 columns while validation got 1, for a week |
| RC mode | `AL_RC_MODE` was never set; cost **0.032 genomic r** |
| the input standard | a launcher comment said "taken from harness_standard" and was worth nothing |
| `AR_PER` / `AR_ROUNDS` | applied, then clobbered by a `case` fallback on the array index |
| the time cap | see [§1.5](#15-time-caps-must-scale-with-d-and-with-the-gpu) |
| which **kind** of label a yeast run trained on | not recorded at all before 2026-12-24; measured and oracle corpora are both yeast, both the right shape, and both produce plausible numbers. Now `label_source` on every meta, and `ar195_verify` **fails** a cell whose models disagree |
| whether the loss was balanced per condition | likewise not recorded; now `loss_standardization` on every meta, with the weights and the variances they came from |

The tool that accepts only artefacts (`config.json`, `labels.npz`, model metas) as evidence:

```bash
.venv/bin/python scratchpad/dec23/ar195_verify.py '<out_dir>/cell_*' \
  --rounds 12 --per_round 4 --n_out 2 --logs '<logdir>/*.log'
```

One thing it cannot read from artefacts: a round whose **LLM call fails is printed and then
skipped**, leaving no file behind. A cell drained by a session limit finishes early with exit 0 and
looks exactly like a cell that finished — hence `--logs`.

**Run the verifier on the first cell of every wave, before the wave is worth anything.**

---

## 2. Yeast specifics

### 2.1 The oracle is DREAM-RNN, with two known gaps now fixed

Loader: `_load_yeast_dream_oracle()` in `experiments/exp1_1_scaling.py` (~line 712). It searches,
in order:

1. `outputs/yeast_prod/fold_*_e12_prod/best_model.pt` — **the current oracle** (ye43 rebuild):
   10 folds, 12 epochs, `best_epoch` 10–11, reverse-complement channel wired correctly. Scored on
   the real DREAM 2022 test set (71,103 held-out sequences, zero train overlap):
   **Pearson r 0.9647 / r² 0.9307 / Spearman 0.9673** as an ensemble, 0.9595 for a single fold.
2. `outputs/oracle_dream_rnn_yeast_kfold_v2/oracle_*/best_model.pt` — **the superseded one**, kept
   only to reproduce pre-Nov-23 pools. Every fold stopped at **epoch 6 of 6** (i.e. truncated, the
   schedule never let it converge) and **had never seen the reverse strand** (the RC channel was
   always zero).

If you label anything, confirm from the pool's own `oracle_id` stamp that it came from the first,
not the second. A pool labelled by the truncated oracle is not comparable with anything here.

**There is only one competent yeast oracle.** The AlphaGenome yeast oracle we trained as a second
opinion is unusable: r = 0.61 against the DREAM-RNN's 0.96 on the same held-out data. Score on the
**71,103 real DREAM labels**, not on a second model's opinion.

### 2.2 The condition pair: glucose/glycerol, not complex/defined

The study needs one pair of yeast conditions, and what the library will spend oligos on is the
**difference** between them. The deciding number is therefore the **absolute contrast recovered**,
`r²_diff × var(diff)`, not a normalised correlation — a normalised score picks the pair whose
differences are smallest.

| pair | between-condition r | recoverable contrast `r²_diff × var(diff)` |
|---|---|---|
| **glucose / glycerol (de Boer carbon sources)** | **0.776** | **1.433** |
| galactose / glycerol | 0.880 | 0.451 (best `r_diff` 0.325, least absolute signal) |
| glucose / galactose | 0.821 | — |
| complex / defined (Vaishnav 2022) | 0.978 | 0.248 |

**Decision: glucose/glycerol.** 5.8x the recoverable contrast of complex/defined. **It is the
repo's default corpus**, and the metric above lives in `albench/core/contrast.py`
(`contrast_metrics`), computed and stamped into every two-condition model's meta as
`val_contrast_recovered`. `r2_from_corr` and `r2_explained` are both reported and are *not*
the same number: the first is `r_diff**2` (ranking only, scale-free), the second is
`1 - SSE/SST` (ranking **and** scale, which a miscalibrated head fails). Closing the gap
between them is what distinguishes a loss that changed the learning from one that only
rescaled the output.

Two traps in the complex/defined option:

- The published complex/defined test files are **normalised differently** (sd ratio 0.66), so about
  **80% of their difference variance is a level artefact**, not biology. Verified before any model
  was trained, and still true.
- ~~Their two training files are labelled `Glu` (complex media) and our de Boer carbon-source file
  is also labelled `Glu`. Different experiments on a different axis — they must not be pooled on
  the strength of a shared label.~~ **WRONG, retracted 2026-12-24.** They are the *same*
  measurement: 3,000,000 of 3,000,000 sampled sequences shared, r = 1.0, every value identical to
  the last digit. Vaishnav's complex-media training data is the de Boer 2020 pTpA glucose library.
  The decision below is unaffected — it rests on the contrast numbers, not on provenance — but the
  two datasets are **not independent**, and treating them as two axes double-counts one of them.
  See [§6.3](#63-vaishnav-2022-complexdefined--and-what-it-actually-is).

A third, measured rather than assumed: the Vaishnav complex and defined training sets were briefed
as disjoint random libraries. A 320k × 320k sample already shared 1,501 sequences, which at those
rates implies millions, so the join must be done exactly (`scratchpad/nov25/yp165_prep.py
vaishnav-paired`), and a disjoint reading is kept only as a control.

Caveats to carry: glucose is the **least reliable** of the three conditions by replicate
correlation (Glu 0.725, Gly 0.832, Gal 0.930), and `pair_GluGly.tsv` has **1,013,124 rows** against
`pair_GalGly.tsv`'s 3,000,000 — so compare the two pairs at **matched volume**
(`scratchpad/nov25/yl147_pair_matched.sbatch`), never at their own maxima.

**One modelling result worth carrying into Track A**: in `outputs/yl151`, a two-head model's
difference output had a positive r and a **negative** variance explained on every pair — a head
ranked correctly and scaled wrongly. An MSE averaged over outputs is dominated by the
largest-spread output, and `var(level) ≈ 18` against `var(diff) ≈ 4–8`, so the difference head
never leaves its initialisation. **Standardise the targets before the loss**, and record the gap to
the `r²` bound: clearing that bound is what distinguishes a loss that changed the learning from one
that only rescaled the output. A **shared trunk branching late** beats two independent towers on
the difference, because correlated errors cancel in the subtraction.

### 2.3 The eval panel, and the one thing that reads backwards

**The in-distribution axis is inverted relative to human.** In the human study the training
corpus is genomic and random sequence is the extrapolation. In yeast the training corpus *is*
random promoters, so `random` is the in-distribution reference — it plays the role human
`genomic` plays — and `native_genomic` is the extrapolation. A panel read the human way round
reports the easy class as hard and the hard class as easy. This is the single most likely
misreading for anyone arriving from the human side.

The panel is the DREAM test set split by the challenge's own subsets, with measured MAUDE
labels, grouped into the human study's categories so the two organisms line up
(`albench.yeast.data.PANEL_ROLES`):

| role (human vocabulary) | DREAM class | n | r at 1M training rows |
|---|---|---|---|
| **in-distribution reference** | `random` | 6,349 | **0.9147** — and the first to saturate |
| **extrapolation** | `native_genomic` | 578 | **0.7530** — headroom |
| motif rearrangement | `motif_tiling` | 2,626 | 0.9077 |
| motif rearrangement | `motif_perturbation` | 3,288 | 0.8984 |
| activity extremes | `low_expression` | 997 | 0.4212 — headroom |
| activity extremes | `high_expression` | 968 | **0.1237 — does not improve with more random data** |
| hard cases | `challenging` | 1,953 | 0.7950 — headroom |
| variant effect | `snv` | 46,641 | — |
| (all) | | 71,103 | 0.8869 |

"Motif rearrangement" is the PI's name for the human study's old "designed" category; it is
used here so the categories match across organisms.

**Where to look.** `high_expression` and `low_expression` are where the movement is, and
`high_expression` is the one that extra random training data does *not* fix — which makes it
the endpoint that will separate corpora rather than sizes. `random` will stop discriminating
first. `native_genomic` is the extrapolation endpoint and at n=578 it is small, so expect it
to be noisy; measure that noise (§3.2d) before leaning on it.

There is still **no out-of-distribution set** in the human `ood` sense. `native_genomic` is
the nearest thing and it is a different thing.

### 2.4 The split: there are no chromosomes, so say what you did instead

The human holdout logic — chr7/chr13 test, chr19/21/X validation — has nothing to attach to
here. These are random 80-mers with no genomic coordinate. **Do not reuse the chromosome
logic by habit; it will silently do nothing.**

What is used instead, fixed once in `scripts/yeast/build_yeast_corpus.py`:

- a **random split under seed 42**, applied after deduplication, with the eval panel and the
  validation rows excluded by sequence — compared on the 150 bp window, not the raw row, since
  two rows that differ only outside the 80 bp variable region are the same input to a student;
- **`val_glugly20k.npz`** (the default), 20,000 **two-condition** rows carved from the *tail*
  of the same shuffled de Boer pool the `pair_GluGly_d*` corpora are taken from the *head* of,
  so no pair corpus at any size can contain one of them — exact disjointness is a property of
  the slicing, not a thing to hope for;
- `val_dream20k.npz`, 20,000 single-condition rows from the DREAM validation split, disjoint
  from every `random_d*` corpus — for a single-condition run;
- the same rows for every arm, so a corpus comparison varies the corpus and nothing else.

**One substitution is not zero substitutions, and the tail carve does not give it to you.**
Of the 22,000-row tail carve, **4 rows had a one-substitution neighbour in the remaining
991,117** (an earlier carve with no margin had 3 in 20,000). That is not a random-sequence
coincidence — an 80-mer has 4^80 neighbours, so chance collisions at this scale are nil — it
is real near-duplication in the de Boer library,
the same oligo with a synthesis or sequencing difference. They are dropped from the
**validation** side (the tail is cut 2,000 rows wider than it needs to be for exactly this),
never from the pool, so the corpora stay byte-identical prefixes of the same shuffled order
and every number measured on them stays comparable. `--val-margin` is the knob.

**And it is audited, not assumed.** `scripts/yeast/audit_split.py` measures the half that
construction does not cover. Exact overlap is excluded by construction; near-duplication is
not, and here it has a specific and plausible source: 46,641 of the panel are SNV ref/alt
pairs differing in **one base**, so a corpus row that is the reference of a test alternate
half-memorises the exact substitution that class measures. The audit enumerates all 240
single-substitution neighbours of every panel sequence and looks each one up — exact, not
approximate, and the only distance that matters for a set built by substitution. Two silent
overlaps have already cost this project a re-run (`gc_matched` sharing 285–317 sequences with
`gc_sweep`; `zoonomia_orthologs` at 15.4% exact duplicates), both of which looked like
generalisation.

**Result, re-measured 2026-12-24** on `pair_GluGly_d600000` + `val_glugly20k` (the default),
`random_d600000` + `val_dream20k`, and `random_d1000000` + `val_glugly20k` (the cross-source
case, which construction does **not** cover), against all 63,400 classified panel sequences:

```
                                        pair/glugly   random/dream   random_1M/glugly
eval panel, exact overlap with corpus        0             0                0
eval panel, one substitution from corpus     0             0                0
validation, exact overlap with corpus        0             0                0
validation, one substitution from corpus     0             0                0
corpus rows unique                      600,000/600,000  600,000/600,000  1,000,000/1,000,000
corpus row length                            150 bp, every row
```

Zero on every class, including the 46,641 SNV sequences, which is the result the SNV argument
above predicts only if the corpus really is disjoint. The third column matters: the DREAM and
de Boer libraries are different experiments, so nothing in the construction says a de Boer
validation row cannot appear in a DREAM corpus — the pretrain-on-`random`-then-finetune route
depends on it not happening, and it does not. Run it on any corpus you build; it **exits
non-zero on any overlap**, so it can sit in a build step:

```bash
python scripts/yeast/audit_split.py --corpus outputs/yeast_corpus/pair_GluGly_d600000.npz \
  --val outputs/yeast_corpus/val_glugly20k.npz
```

Output: `logs/yd207/split_*.json`, and the earlier run at
`/grid/koo/home/christen/nov25_extra/outputs/yd206/split_*.json`.

For the two-condition arm the paired set is `pair_GluGly.tsv`, **1,013,124 rows** measured in
both conditions; after deduplication, panel exclusion and the 22,000-row validation carve,
**991,117 are available for training** — that is the ceiling for a two-condition model, and
the 600k rung uses 61% of it.

**2026-12-31: the ceiling rungs now exist.** `pair_GluGly_d900000`, `_d975000` and `_d990000`
were built (`scratchpad/w340/w340_corpus.sbatch`, job 4685251) with the same seed 42, the same
`--val-size 20000 --val-margin 2000`, and therefore the same permutation: all four existing
rungs came out row-for-row identical to the copies already on disk, measured across 8 files in
two directories, so 30k→990k is one nested ladder. Requesting 1,000,000 and 1,013,124 is
refused by the builder and the log names the real ceiling — the TSV's 1,013,124 rows become
1,013,117 unique after the 150 bp normalisation, and 22,000 are the validation candidate
block. `val_glugly20k.npz` is **reused, not re-carved** (the rebuild is row-for-row the
existing file) and re-audited against the 990k pool: **0 exact and 0 one-substitution
overlaps** over 20,000 validation rows × 240 neighbours each, plus 63,400 eval-panel rows
(`$K/w340/split_pair_full.json`). The same carve drops 4 rows that *were* one substitution
from the pool; at 4^80 neighbours those are real near-duplicate oligos in the de Boer library,
not chance, which is why an exact-match test alone is not enough here.

A larger single-condition set for pretraining comes from the
DREAM `train.txt` (6,065,325 unique usable rows), but it is **glucose only**, so a model
pretrained on it has seen one arm of the pair and not the other.

### 2.5 Cost

Yeast runtime is **~10x mammalian** at comparable settings, and the yeast base sizes are 600k and
6M rather than 30k–300k. Experiment *selection* therefore matters more than it does in human:
the cheapest way to save a yeast GPU-month is not to run the arm. [§1.1](#11-loop-shape-does-not-matter-corpus-does)
is the single biggest saving available.

---

## 3. What the repo actually has for yeast — and what it does not

**Read this section before promising anyone a result.** Several things that read as "supported"
are not.

### 3.1 What exists and works

Rebuilt 2026-12-24. Everything below has been run; §3.3 says exactly what was run and what it
produced, so none of this rests on "the code is there".

| thing | where | state |
|---|---|---|
| **yeast input standard** (150 bp DREAM window, 4 channels, no flank context, no shift) | `albench/yeast/standard.py` | the one place the constants live. A proposal cannot change it; a run that differs says so with a flag |
| **yeast encoder**, vectorised | `albench/yeast/encoding.py` | asserted row-for-row identical to `data/yeast.py` and to the oracle's own encoder (`tests/test_yeast_standard.py`, 8 tests) |
| **yeast corpus / validation / eval-panel loaders**, with label-stamp guards | `albench/yeast/data.py` | refuses a human pool, the superseded yeast oracle, anything unstamped, and a validation set whose **column count** disagrees with the corpus — **no `HP_ALLOW_UNSTAMPED` needed** |
| **yeast student harness**, single- and two-condition | `albench/yeast/harness.py`, CLI `scripts/yeast/bench33_yeast.py` | writes the same `labels.npz` / `r*_menu_*.npz` / `_meta.json` layout the human harness does; per-condition r, the contrast endpoint and the panel column are all in the meta |
| **the contrast endpoint** `r2_diff x var(diff)` | `albench/core/contrast.py` | absolute recovered variance, not a ratio; computed by both harnesses and by the architecture loop |
| **the label-source vocabulary** (`measured` / `oracle` / `mixed(...)`) | `albench/yeast/standard.py` (`label_source`), enforced in `albench/yeast/data.py` | every stamp is classified, an unclassified one **raises** rather than defaulting; the search defaults to `measured`, mixing is refused unless asked for and is then stamped so it cannot pass as pure |
| **per-condition loss standardisation** | `albench/core/label_scaling.py` | weights each condition by 1/var of its training column, rescaled to **mean 1** so the loss magnitude — and the effective learning rate — is unchanged. Exactly 1.0 for a single-condition run. Measured A/B in [§3.5](#35-what-standardising-the-loss-per-condition-actually-changed) |
| **`--task yeast`** on the architecture loop | `albench/arch_search/arch_autoresearch.py` | routes training, validation and the eval panel through `albench/yeast`; takes `--n_out` and the validation set **from the pool**; refuses the human input standard, a human pool, and a column-count mismatch by name |
| **yeast assets declared** | `albench/core/paths.py` | 9 of them; `albench doctor` now says something true about yeast |
| **nested yeast corpora**, measured labels, CPU-only build | `scripts/yeast/build_yeast_corpus.py`, `outputs/yeast_corpus/` | `pair_GluGly` 30k→600k (**the default**, two columns, `deboer_measured`) and `random` 30k→1M (one column, `dream_measured`); nestedness asserted at build time |
| **two-condition validation set** | `outputs/yeast_corpus/val_glugly20k.npz` (asset `yeast_pair_val_cache`) | **the default.** 20,000 glucose/glycerol rows, measured, tail-carved, 0 exact and 0 one-substitution overlaps |
| **single-condition validation set** | `outputs/yeast_corpus/val_dream20k.npz` (asset `yeast_val_cache`) | 20,000 DREAM val rows, measured labels, disjoint from every corpus and from the panel |
| **the split audit**, exact + one substitution, for panel **and** validation | `scripts/yeast/audit_split.py` | exits non-zero on any overlap, so it can sit in a build step rather than being read |
| **yeast eval panel** | `albench.yeast.data.load_eval_panel`, from `data/yeast/eval_classes_v2.npz` | 8 DREAM test classes with measured labels — see §3.2(a) for what it does *not* contain |
| yeast dataset loader, real plasmid context, 6-channel encoding | `data/yeast.py` | works; flank literals **verified against the raw DREAM file** (100% of 400,000 sampled rows) |
| yeast DREAM-RNN oracle (10 folds) | `outputs/yeast_prod/fold_*_e12_prod/` (cluster) | works, r 0.9647 — see [§2.1](#21-the-oracle-is-dream-rnn-with-two-known-gaps-now-fixed) |
| oracle loader dispatch | `experiments/exp1_1_scaling.py::_load_oracle(task="yeast", oracle_type="dream_rnn")` | works |
| oracle training / folds / eval classes | `experiments/train_dream_rnn_oracle.py`, `scripts/build_yeast_folds.py`, `scripts/build_yeast_eval_classes.py`, `scripts/pipelines/yeast_oracle.sh` | works |
| RC-augmentation regression test | `tests/test_yeast_rc_aug.py` | works |
| rebuilding the condition pair from GEO | `scripts/yeast/build_condition_pair.py` | exact inner join on the 150 bp window, with the duplicate count reported; the asset's `how_to_get` now names a script that exists |
| yeast pool generation + labelling | `scripts/build_pool.py --task yeast --oracle dream_rnn` | works, **for 5 strategies only** (§3.2c); `--oracle-id` now follows `--task` instead of defaulting to the human oracle |
| built yeast pools | `outputs/grid_pools/yeast_raw/*.npz` (cluster) | 5 strategies × 30k, generation seed 42, stamped `yeast_dream_rnn_ye43_10fold` |
| condition-pair analysis | `scratchpad/nov25/{vz157_characterize,vd158_learn_difference,yp165_prep,yp165_train,yp165_report}.py` | works; produced [§2.2](#22-the-condition-pair-glucoseglycerol-not-complexdefined) |
| size ladder on the condition pair | `scratchpad/nov25/yeast_ladder.py` | works; holds the **pair** out together, so the difference is not leaked |
| Track B stage runners | `scratchpad/nov25/{build_mix_pool,retrain_top8,make_stageB_manifest,make_stageC_manifest}.py` + `stage{B,C}_manifest*.tsv` | **now in git** (they were cluster-only) |

### 3.2 What is still missing — state this plainly, do not design around it silently

**(a) The eval panel has no out-of-distribution set, and its axis is inverted.**
See [§2.3](#23-the-eval-panel-and-the-one-thing-that-reads-backwards) for the panel, the role
each class plays in the human study's vocabulary, and the per-class profile to expect. The
gaps: there is **no yeast equivalent of the human `ood` endpoint** — `native_genomic` is the
extrapolation endpoint and at n=578 it is small and will be noisy; the classes **overlap**
(motif-perturbation references are themselves random sequences), so their average is not a
mean over disjoint data; and the three paired classes are scored as plain correlations over
all members, while the quantity those classes exist for is the ref/alt **difference**
(`scripts/analysis/eval_yeast_oracle_by_class.py` computes that separately, and it should be
wired into the harness before a paired-class result is reported).

**(b) The time budget is still human-measured — and until 2026-12-27 the tool named here could
not read a single meta this study has produced.**
`albench/core/time_budget.py`'s constants come from 17,326 human K562 model metas. Yeast
runtime is roughly 10x mammalian per sequence and the yeast ladder starts at 600k, so
`per_model_cap_min()` is extrapolating well outside what it was fitted on. Re-measure with
`scripts/analysis/cap_audit.py` on your own yeast metas before the first real wave, and edit
`time_budget.py` and nothing else. The harness writes `cap_hit` so the audit has something to
read.

**Before you trust that instruction, read what it did.** `cap_audit.py` keys on `D`,
`epochs_trained` and `train_time_sec`. The architecture loop never stamped `D` at all, and
`albench/yeast/harness.py` writes `epochs_run` rather than `epochs_trained` — so the audit
matched **0 of 682** ar195 metas and **0 of 247** y230 ones, printed `0 model metas` and
**exited 0**. A tool that cannot do its job was indistinguishable from a cap that is fine.
Fixed on 2026-12-27: both spellings are read, the training size falls back to the `_d<N>` in
the directory name (flagged in the output, because a filename is a convention and not a record
of what was loaded), and a zero-row run now exits 2.

Two things fell out of the first run that could see the data:

- **`GPU_FACTORS["V100"] = 5.0` is the measurement, not the safety margin the docstring claims
  it is.** At matched `D` the per-epoch ratio is **5.02x** (D=75k) and **4.94x** (D=300k). The
  documented "measured 2.8–3.6x" does not reproduce. So the 55% truncation in ar195 is *not* a
  too-small GPU factor — it is `MINUTES_AT_REFERENCE_D`: the same audit puts the p90 V100 need
  at D=300k at **831 min** against the **587** this module recommends.
- **Both numbers are still unpaired.** Of 665 (architecture, D) combinations in ar195, exactly
  **3** ran on both GPU classes, so neither ratio can separate the hardware from the mix of
  architectures that happened to land on each class. The paired measurement — same
  architecture, same size, same seeds, both classes — is running as `scratchpad/dec27/tb253_*`.
  **Do not edit the constants from the unpaired numbers above.**

The yeast metas cannot be rescued by the filename fallback (y230's cells are named
`y230_base_r1`, with no size in the path), so the yeast constants genuinely need new runs.
`tb253` supplies them: `bench33_yeast.py` stamps `D`, and its runs are uncapped, so their
epochs-to-best is the uncensored quantity the constants are meant to be fitted on.

**(c) Only 5 of the 9 reservoir strategies run under `--task yeast`, there is no yeast
`genomic` reservoir, and none of them can be labelled in TWO conditions.**
*(This is the blocker the architecture search now routes around by training on the measured
de Boer pair — see the start-here block and §4.1. It is still a blocker for Track B.)*
A generated sequence has no de Boer measurement, and the only competent yeast oracle (ye43
DREAM-RNN) predicts one condition. So every generated reservoir is single-condition, and a
reservoir × acquisition comparison **on the contrast objective** cannot be run at all today —
only on the single-condition one. Say which objective a Track B result is about.
Working: `random`, `random_gc_sweep`, `motif_shared_core`, `motif_ct_enriched`,
`motif_syntax_core` — the ones that *generate*. The ones that *derive*
(`partial_mutagenesis`, `evoaug_structural`, `gc_matched`, `dinuc_shuffle`) are refused
outright by `build_pool.py`, because the only candidate pool wired up is the human genomic
background and running them would drop an 80-bp fragment of a human CRE into the yeast
promoter context. **The refusal is correct.** The missing piece is a yeast `genomic` reservoir
of native *S. cerevisiae* promoter fragments, which does not exist and is the arm a yeast
reservoir comparison most needs — the human result that the reservoir matters ~4x more than
the acquisition rule was measured against a genomic baseline that yeast does not have.

Note what this does *not* block: `random` is available as a base corpus at every size from
measurements alone, so Track B's **matched from-scratch control** — the comparison that
decides anything — can be run today.

**(d) The yeast noise floors are unmeasured.** *(Being measured: `tb253`, launched
2026-12-27.)*
§5.3 gives the human between-seed and between-pool standard deviations. The yeast equivalents
do not exist, so no yeast ranking can be called yet. Measuring them is cheap and is the first
thing worth spending GPU on: replicate cells of one configuration, which §1.2 says you need as
the denominator anyway.

`scratchpad/dec27/tb253_*` buys this: four architectures spanning 1.3M–5.7M parameters
(`dream_rnn` plus three taken from y230 metas' own `source` field), 6 seeds at D=30k and 4 at
D=100k, on both GPU classes, uncapped. ~66 GPU-h. The endpoints are pre-committed in
`scratchpad/dec27/tb256_floor_readout.py` and include the floor on the **contrast** endpoint,
which is what the library is actually bought for and which has no floor at all today.

**Why a floor is needed even though y230 shipped replicate cells.** y230's own within-arm
across-cell sd is a denominator for *cell-best* validation Pearson. It is not a seed floor,
and cell-best is a **maximum over however many models that cell trained** — which the arms did
not match: 6 models per cell in `base` against 19 in `prixfixe`. Matching the draw count by
subsampling every cell to the smallest (`scratchpad/dec27/tb251_prep.py`, exploratory, written
after the wave finished) collapses the effects:

| arm | models/cell | P1 raw − base | P1 draw-matched − base |
|---|---|---|---|
| `elites` | 18 | +0.0108 (null) | +0.0097 (null) |
| `framing` | 11 | +0.0051 (null) | +0.0038 (null) |
| `placebo` | 15 | **+0.0153 (DIFFERENT)** | +0.0031 (null) |
| `prixfixe` | 19 | **+0.0149 (DIFFERENT)** | +0.0089 (null) |

Read raw, the pre-committed rule calls `placebo` and `prixfixe` different from `base` — and
since `placebo` ≥ `prixfixe`, it would have reported "a longer, more authoritative prompt
helps". Draw-matched, **every arm is a null**, which is the clean negative the design was built
to produce and agrees with §1.1. The matched statistic is conservative (the smallest cell has
only 2 models, which inflates its sd), so report both; the direction is not in doubt, because
the raw gaps shrink 3–5x under matching. **Any future arm comparison must either equalise
models per cell or report a draw-matched statistic.**

~~**(e) `scripts/build_pool.py` still defaults `--oracle-id` to the human oracle.**~~
**Fixed 2026-12-24.** The stamp now follows `--task`: `oracle_v3` for k562,
`yeast_dream_rnn_ye43_10fold` for yeast, and the chosen value is printed. The guard in
`albench/yeast/data.py` and the default now say the same thing instead of contradicting each
other. The five pools on disk were already correct.

~~**(f) `ar195_verify.py` encodes the HUMAN standard and will flag a yeast cell.**~~
**Fixed 2026-12-24.** The expected values are now a per-task table keyed on the `task` field
the loop stamps (`TASK_STANDARD`): human is `wide`, `ctx (20, 10)`, `seq_len 240`; yeast is
not-wide, `flank_ctx/shift_max == -1`, `seq_len 150`, and a yeast cell that somehow acquired
flank context now **fails**, because that would mean human plasmid attached to a yeast
promoter. It also reports the contrast endpoint and fails a two-condition cell that never
computed one. The artefact *layout* was always shared — a yeast meta carries `val_pearson`,
`n_params`, `best_epoch`, `report`, `history`, `cap_hit`, plus `task` and `input_length` — so
`ar195_truncation`, `ar195_axes` and `ar195_diversity` already read yeast cells.

~~**(g) The loss is not standardised per condition, and §2.2 says it should be.**~~
**Implemented and measured 2026-12-24. The measurement is
[§3.5](#35-what-standardising-the-loss-per-condition-actually-changed), and it is mostly a
negative result — which is the useful kind here, because the alternative was assuming it
helped.** `albench/core/label_scaling.py` weights each condition by 1/var of its own training
column, with the weights rescaled to **mean 1** so the loss magnitude — and therefore the
effective learning rate — is unchanged and an A/B of the two is not a learning-rate change in
disguise. It is on by default for a two-condition run (`--loss_standardize auto`,
`--standardize-loss` in `bench33_yeast.py`), exactly 1.0 for a single-condition one so no
human number can move, and stamped into every model's meta as `loss_standardization`.

Read the variances before expecting much of it, because they are the whole story. Measured on
the corpora the students actually train on, not quoted from a characterisation script:

| corpus | n | var(glucose) | var(glycerol) | var(diff) | r(cols) | weights |
|---|---|---|---|---|---|---|
| `pair_GluGly_d30000` | 30,000 | 17.328 | 18.162 | 7.878 | 0.778 | 1.0235 / 0.9765 |
| `pair_GluGly_d100000` | 100,000 | 17.250 | 18.149 | 7.798 | 0.780 | 1.0254 / 0.9746 |
| `pair_GluGly_d600000` | 600,000 | 17.155 | 18.125 | 7.766 | 0.780 | 1.0275 / 0.9725 |
| `val_glugly20k` | 20,000 | 17.151 | 18.093 | 7.541 | 0.786 | — |

A 2.5% reweighting — it moves each column's share of the loss from 48.8/51.2 to 50.1/49.9.
The `yl151` failure that motivates standardising had a *level* head and a *difference* head
whose variances differed about twofold; glucose against glycerol differ by 5%. The A/B in
§3.5 is what that buys: **level accuracy unchanged** (+0.0050 at D=30k against a seed sd of
0.0101; −0.0004 at D=100k), **the contrast up at both sizes but by less than the unweighted
arm's own seed spread** (+0.2365 against sd 0.2552; +0.0115 against sd 0.0136), and the
seed-to-seed spread of the contrast 2.8–3.9× smaller, which is suggestive and not
established on three seeds. The change is worth keeping because it makes the loss invariant
to the per-condition scale **for the next pair, and for any level/difference
parameterisation**, not because it rescues this one.

**(h) Selection is still on the mean per-condition r, not on the contrast. STILL OPEN, and
still a deliberate hold.**
The architecture loop picks the best epoch and ranks designs on validation Pearson averaged
over the conditions; `val_contrast_recovered` is computed, printed and stamped, but it does
not drive selection. Changing the objective a search optimises is not a thing to do in the
same change that makes the objective measurable — and, as of 2026-12-24, not in the same
change that alters the loss either, so it was left alone again. It means a wave run today
finds models that are good at *levels* and reports how good they happen to be at the
*difference*. Decide this before the first real wave; §4.1 step 0.

**There is now a measurement to decide it on, and the two axes genuinely disagree.** Over the
12 designs of the §3.4 cell, mean val r spans 0.6197–0.8403 while recovered contrast spans
0.0056–1.0678 — a **190x** range against a 36% one. And two designs sit *8th and 9th of 12 on
val r but 12th and 11th on the contrast*, with difference heads that are anti-correlated
(slope −0.206) or numerically meaningless (slope −74,843) while both level heads score
normally. Ranking on the mean column r keeps those two and calls them ordinary. That is no
longer an argument from first principles; it is a table (§3.4). The honest caveat: every
model in that cell was truncated by the time cap, it is one seed at D=30k, and §1.2 says a
difference is not a difference until it is read against a replicate floor.

What the loss work says about that decision, for whoever takes it: per-condition
standardisation is **not** a partial substitute for ranking on the contrast. Balancing two
nearly equal-variance levels moved the recovered contrast by less than one seed's worth of
spread at both sizes measured (§3.5), so if the deliverable is the difference, **the
objective is the lever and the loss is not**. One line in `arch_autoresearch.py` — the `vr`
that goes into `history` and the leaderboard — is still where it is decided.

And §3.5 gives the number that decision needs: the recovered contrast ranges 0.4470–0.6835
at D=30k and 1.2627–1.2742 at D=100k across arms, while a single *architecture* difference
in §3.4 moved it from 0.0669 to 0.1979 at D=30k on two epochs. The spread the architecture
axis opens is where selecting on the contrast could pay; the loss axis is spent.

### 3.3 What was actually run on the SINGLE-condition corpus, and what it produced

Two jobs on CSHL, 2026-12-24, both on a single MIG slice (`migq`, 10.8 GB), neither taking a
GPU from the live architecture wave.

**`scratchpad/dec24/yd203_yeast_smoke.sbatch` — the refusals and the student harness.**

A guard that has never fired is a guard nobody has tested, so it runs all three and fails the
job if any of them *succeeds*. All three fire:

```
--task yeast without --val_cache   -> "the default validation set is human chr19/21/X ..."
--task yeast with --flank_ctx 20   -> "--flank_ctx/--shift_max are the HUMAN input standard ..."
a human oracle_v3 pool             -> "is stamped 'oracle_v3', the HUMAN K562 oracle ..."
```

> **One of those three changed on 2026-12-24.** `--task yeast` without `--val_cache` no
> longer refuses: it resolves the yeast validation asset whose column count matches the
> corpus and prints which one it took. The guard's purpose — never reach for the human
> chr19/21/X default — is served better by that than by refusing, and the replacement guards
> (a corpus and a validation set that disagree on column count, in **both** directions) are
> exercised in §3.4. The sbatch above was edited to match; the other two refusals are
> unchanged.

Then one DREAM-RNN student, 4,199,553 parameters, on the 30k measured corpus, 39 seconds for a
2-epoch smoke:

```
corpus=random_d30000.npz (dream_measured) D=30000 val=val_dream20k.npz n=20000
panel={random:6349, native_genomic:578, high_expression:968, low_expression:997,
       challenging:1953, snv:46641, motif_perturbation:3288, motif_tiling:2626}
val 0.4263  random 0.6323  native_genomic 0.1529  high_expression 0.1760
low_expression -0.2908  challenging 0.2838  snv 0.3613  motif_perturbation 0.6183
motif_tiling 0.7766
```

**Those numbers are a 2-epoch smoke and are not a result.** They are here because their
*shape* is the check: a model scored against the wrong organism's labels gives ~0 everywhere,
and this does not. The negative on `low_expression` is what an unconverged model does on a
narrow class, not a bug.

**`scratchpad/dec24/yd204_arch_cell.sbatch` — the architecture loop under `--task yeast`.**
Same corpus, same validation set, same panel, with the proposer live. The loop reports

```
task=yeast corpus=outputs/yeast_corpus/random_d30000.npz labels=dream_measured n=30,000
val=outputs/yeast_corpus/val_dream20k.npz n=20,000
yeast eval panel: random=6,349 ... (measured DREAM labels; there is NO out-of-distribution set here)
train=30,000 val=20,000 test=6,349 evals=8
[round 0] 3 proposals
  r00_arch_00 r=0.7931 val=0.5899 2,585,322p muon 11ep 218s  Dense Multi-Scale Conv with Squeeze-Excitation
  discard: too many parameters: 19,586,369 > 8,000,000
  discard: too many parameters: 10,482,721 > 8,000,000
```

The proposer writes architectures sized for the yeast input — the first one declared
`nn.Parameter(torch.randn(1, 150, 128))`, i.e. it read `seq_len=150` off the contract rather
than the human 240. The discards are the parameter cap working, not a failure.

**The first scored yeast model**, by role (recomputed from `labels.npz` and the prediction
arrays, not read out of the meta):

| role | class | this model, D=30k, 2.59M params, 11 epochs | reference, D=1M |
|---|---|---|---|
| in-distribution | `random` | 0.7931 | 0.9147 |
| extrapolation | `native_genomic` | 0.3398 | 0.7530 |
| motif rearrangement | `motif_tiling` | 0.8306 | 0.9077 |
| motif rearrangement | `motif_perturbation` | 0.8241 | 0.8984 |
| activity extremes | `high_expression` | **0.1765** | **0.1237** |
| activity extremes | `low_expression` | −0.1365 | 0.4212 |
| hard | `challenging` | 0.3539 | 0.7950 |
| variant effect | `snv` | 0.6810 | — |
| | validation | 0.5899 | — |

This is a 30k, 11-epoch, 15-minute-capped model against a 1M-row reference, so **it is not a
result**; the shape is the check, and it is the right shape. The classes order the way the
reference orders them, and every one of them is below the reference — **except
`high_expression`, which is already at the reference value from 33x less data.** That is
exactly what §2.3 says about that class, arrived at independently, and it is the clearest sign
the panel is wired to the right labels: a model scored against the wrong organism would be
near zero everywhere, and a model scored against the right labels reproduces a known ordering.

Both are checked by `scratchpad/dec24/yd203_check.py`, which reads the artefacts and refuses
to be satisfied by their existence: `task=yeast` and `input_length=150` in every meta, eval
sets that are DREAM classes and not the 18 K562 sets, a yeast validation stamp, and no
constant or non-finite prediction array.

### 3.4 What was run on the TWO-condition corpus, which is the one that matters

`scratchpad/dec24/yd207_two_condition.sbatch`, one MIG slice, 2026-12-24. The corpus rebuild
and the split audit ran separately on CPU (`scripts/yeast/build_yeast_corpus.py --what pair`,
then `scripts/yeast/audit_split.py`).

**The shapes, read off the files** — this is the whole bug in four lines:

```
outputs/yeast_corpus/pair_GluGly_d600000.npz   (600000, 2)   stamp=deboer_measured
outputs/yeast_corpus/val_glugly20k.npz         (20000, 2)    stamp=deboer_measured   <- NEW
outputs/yeast_corpus/random_d600000.npz        (600000,)     stamp=dream_measured
outputs/yeast_corpus/val_dream20k.npz          (20000,)      stamp=dream_measured
```

**Six refusals, every one of which fired** (the job fails if any of them *succeeds*, because
a guard that has never fired is a guard nobody has tested):

```
2-column corpus + 1-column val   -> "...has 2 label column(s) but val_dream20k.npz has 1 ...
                                     asset 'yeast_pair_val_cache'"
1-column corpus + 2-column val   -> the same, the other way round, naming 'yeast_val_cache'
--n_out 1 on a 2-column pool     -> "...the pool has 2 label column(s). Pass --n_out 2, drop
                                     the flag and let the pool decide, or ..."
--flank_ctx 20 on a yeast run    -> "the HUMAN input standard ... Drop both flags."
a human oracle_v3 pool           -> "is stamped 'oracle_v3', the HUMAN K562 oracle ..."
bench33 with a mismatched --val  -> the column-count refusal, from the student harness
```

**The student harness on its DEFAULTS** — no `--corpus`, no `--val`, nothing about conditions
— picked `pair_GluGly_d30000.npz` and `val_glugly20k.npz` and trained a two-output model:

```
corpus=pair_GluGly_d30000.npz (deboer_measured) D=30000 cols=2 (glucose, glycerol)
val=val_glugly20k.npz n=20000 cols=2
r00_menu_000 dream_rnn D=30,000: best epoch 2 val 0.5921  (40s, 4,199,810 params)
  random=0.6162 native_genomic=0.1390 high_expression=0.1737 low_expression=-0.2948
  challenging=0.2752 snv=0.3396 motif_perturbation=0.6204 motif_tiling=0.7747
  contrast (glucose/glycerol): r_glucose=0.5683 r_glycerol=0.6160
  r_diff 0.0942  recovered 0.0669 (= r2 0.0089 x var 7.5406)
  r2_explained 0.0063  slope 2.183
```

**Those numbers are a 2-epoch smoke and are not a result.** What they are is the check, and
there are four things in them worth reading:

1. **4,199,810 parameters against the single-condition model's 4,199,553** — exactly 257
   more, which is one extra output's worth of weights and bias on a 256-wide head. The
   architecture changed where it should and nowhere else.
2. **The panel profile tracks the single-condition model class for class** (0.6162 vs 0.6323
   on `random`, 0.7747 vs 0.7766 on `motif_tiling`, and the same ordering throughout) even
   though the two models trained on *different libraries*. That is what scoring the glucose
   column against glucose labels should look like; a ravelled or mis-selected column would
   not.
3. **`var(diff)` is 7.54, and the model recovers 0.067 of it.** The contrast endpoint is
   computable, is on the scale §2.2 predicts, and has an obvious ceiling to be read against.
4. **`slope 2.183`** — the predicted difference is under-scaled by a factor of two, with
   `r2_explained` (0.0063) below `r2_from_corr` (0.0089). This is the yl151 signature in
   miniature, at 2 epochs, and it is exactly the instrument §3.2(g) needs. Watch this number
   on a converged run before deciding whether the loss needs standardising.

**The architecture loop, with neither `--n_out` nor `--val_cache` given.** It reported

```
--val_cache not given; using .../outputs/yeast_corpus/val_glugly20k.npz
task=yeast corpus=.../pair_GluGly_d30000.npz labels=deboer_measured n=30,000 cols=2
  (glucose, glycerol) val=.../val_glugly20k.npz n=20,000 cols=2
two-condition run: the DREAM eval panel is measured in glucose only, so every test_* number
  scores column 0; the contrast endpoint r2_diff x var(diff) is on the validation set
train=30,000 val=20,000 test=6,349 evals=8
```

i.e. the **pool** decided the condition count and the validation set followed it, which is
the property that makes the default safe rather than merely convenient. And the cell's own
`config.json` and `labels.npz` say the same thing without the log:

```
config.json  task=yeast  n_out=2  seq_len=150  channels=4  wide=False
             flank_ctx=-1  shift_max=-1
             reservoir_cache=.../pair_GluGly_d30000.npz
             val_cache=.../val_glugly20k.npz          <- resolved, not passed
labels.npz   val_labels (20000, 2)
```

`n_out=2` there was never typed by anyone: it is the pool's column count, and `val_labels`
is 2-wide because the validation set that matched it was chosen for it. That is §1.6 applied
to the setting that was wrong — read from the artefact, not from the launcher.

Its first scored design, at the 15-minute cap on a MIG slice:

```
[time cap 900.0s hit at ep13 of 100 requested]
r00_arch_00 r=0.8695 val=0.8017 24,887,042p muon 14ep 992s
            "Deep dilated convolution tower with shared trunk"
  per-condition 0.7759 0.8274
  contrast r_diff 0.1620  recovered 0.1979 (= r2 0.0263 x var 7.5406)
           r2_explained 0.0262  slope 1.055
```

Three things in that line, again none of them a result:

- `val=0.8017` is the mean of the two per-condition rs (0.7759 glucose, 0.8274 glycerol) and
  `r=0.8695` is the `random` panel class scored through column 0 — the three numbers are
  consistent, which they cannot be if the column selection is wrong.
- **`slope 1.055`, against the 2-epoch smoke's 2.183**, with `r2_explained` (0.0262)
  now essentially equal to `r2_from_corr` (0.0263). The difference head is calibrated here
  and was not there, so the diagnostic separates the two cases rather than always firing.
  This is the measurement §3.2(g) needs, and it is why `r2_explained` is reported next to
  `r2_from_corr` instead of only one of them.
- The proposer, told it is scored on the difference as well as the columns, wrote a **shared
  trunk** — which is what §2.2's measurement says works on the difference. It was told the
  fact, not the answer.

`cap_hit` is true for this model (13 of 100 requested epochs), which is §1.5 working and a
reminder that the per-model budget is still human-measured (§3.2b).

**And then the first five designs said something the single-condition path could not have.**

| design | params | val r (mean) | recovered contrast | slope |
|---|---|---|---|---|
| `r00_arch_00` dilated tower, shared trunk | 24.9M | 0.8017 | 0.1979 | 1.055 |
| `r00_arch_01` conv stem + Transformer | 11.1M | 0.8139 | 0.1966 | 1.028 |
| `r00_arch_02` multi-scale feature pyramid | 52.1M | 0.8058 | **0.1578** | 0.951 |
| `r00_arch_03` SE convs, cross-condition | 32.8M | 0.8237 | 0.2251 | 0.958 |
| `r01_arch_04` DenseNet reuse, condition-specific heads | **3.1M** | **0.8403** | **1.0678** | 0.984 |

**The contrast separates these designs roughly a hundred times harder than the mean column r
does.** Mean val r spans 0.8017–0.8403, a 4.8% relative range. Recovered contrast spans
0.158–1.068 — a **6.8x** range, and `r01_arch_04` alone is 5.4x the design just before it
while being *eight times smaller*. A search ranked on the mean column r is reading a
near-flat axis; the quantity the library is bought for is the one with the dynamic range.
That is the measurement §3.2(h) should be decided on, and it did not exist before today.

`r01_arch_04` also reaches **1.07 of the 1.433 reference recoverable contrast** (§2.2) at
3.1M parameters and 42 epochs under a 15-minute MIG cap, which is consistent with §1.4:
lighter students are not a compromise here. Read none of these as results — one seed, one
cap, D=30k — but the *ordering* and the *spread* are the point.

**The finished wave (12 designs, 3.8 h) says something stronger, and it is the argument for
§3.2(h).** Over all twelve, mean val r spans 0.6197–0.8403 while recovered contrast spans
**0.0056–1.0678, a 190x range**. More to the point, the two axes *disagree about which
designs are worthless*:

| design | val r (mean) | rank of 12 | recovered contrast | rank of 12 | slope |
|---|---|---|---|---|---|
| `r03_arch_09` Dense-Residual, cross-condition | 0.7483 | 8th | **0.0056** | **12th** | −0.206 |
| `r02_arch_07` conv attention, learnable … | 0.7295 | 9th | **0.0121** | **11th** | **−74,843** |
| `r03_arch_10` multi-kernel inception, condition-aware | 0.8376 | 2nd | 1.0392 | 2nd | 0.962 |

Those first two are **mid-pack on the axis the loop currently selects on and dead last on the
one the library is bought for**, and the calibration slope says why: a difference output that
is anti-correlated (−0.206) or numerically meaningless (−74,843) while both *level* heads
score respectably. `r2_explained` goes negative for both (−0.1913, −0.0001) where
`r2_from_corr` stays near zero — which is exactly the pair of numbers §2.2's yl151 failure
calls for, firing on two of twelve real designs rather than on a contrived case. A search
ranked on mean column r would carry both forward as ordinary; ranked on the contrast it
discards them and keeps `r03_arch_10`, which independently rediscovers `r01_arch_04`'s
condition-specific-head idea.

All twelve were **truncated by the 15-minute MIG cap** (1–52 epochs of a requested 85–100),
so this is a cap-limited wave and §3.2(b) — re-measure the time budget on yeast — is the
thing to do before reading more into it than the ordering.

**Read back out of the artefacts**, by `scratchpad/dec24/yd207_check.py` and
`scratchpad/dec23/ar195_verify.py` — never from the launcher. The first requires each meta's
`n_out` to equal the validation column count in `labels.npz`, recomputes `r2_diff x var(diff)`
from the prediction arrays and checks the meta's stored figure against the recomputation:

```
cell_yeast_glugly: labels.npz val_labels (20000, 2) -> 2 condition column(s)
  r00_arch_00: n_out=2 L=150 params=24,887,042  val_r/col=0.7759,0.8274
               r_diff 0.1620 recovered 0.1979 (= r2 0.0263 x var 7.5406)
               r2_explained 0.0262 slope 1.055
      in_distribution      random=0.8695
      extrapolation        native_genomic=0.4355
      motif_rearrangement  motif_tiling=0.8869  motif_perturbation=0.8969
      activity_extremes    high_expression=0.2940  low_expression=-0.2487
      hard                 challenging=0.3693
      variant_effect       snv=0.7478
```

and `ar195_verify`, which used to fail every yeast cell on three checks that are correct for
it, now reads the standard off the cell's `task`:

```
ok   cell_yeast_glugly  task=yeast 3x4 el=0 n_out=2 valcols=2 rc=aug ctx=0/10
     | 1/1 scored, cap 15m, epochs 14-14 of req 100-100, 1 truncated, val_r max 0.8017
     per-condition val r: glucose med 0.7759, glycerol med 0.8274, DIFFERENCE med 0.1620
     contrast recovered (r2_diff x var_diff): med 0.1979 max 0.1979 over 1 models
1 cells, 0 with a configuration mismatch
```

The same check on the two-condition student and on the single-condition control passes
(`n_out=2 / valcols=2` and `n_out=1 / valcols=1` respectively), which is the pair of states
that must both be reachable and must never be mixed.

**One thing the verification found and fixed.** The three reference architectures
(`dream_rnn`, `dream_attn`, `legnet`) are shared with the human path and had
`nn.Linear(..., 1)` hard-coded, so the first two-condition student died on
`shape '[512, 2]' is invalid for input of size 512` **after** the data path had done
everything right — the one place a proposal-driven loop could not have caught it, because a
proposed architecture is told its output width and writes it itself. All three now take
`n_out` (default 1, parameter counts at 1 unchanged and asserted against the counts
registered months ago: 4,199,553 / 4,620,289 / 1,322,465), and `train_student` probes the
model with a two-row forward pass before the optimiser exists. `dream_attn` also had its
positional embedding fixed at the human 240, so it could not run on yeast at all.

**One thing about every number in this section**, including the `val 0.8017 / 0.7759 /
0.8274`, `recovered 0.1979`, `slope 1.055` line that the next section's A/B is often compared
against: they were produced with the **unweighted** loss, which was the only one that existed
on 2026-12-24 morning. They carry no `loss_standardization` field, which is how the loop
recognises such a cell and refuses to resume it with the new loss. §3.5 is the controlled
comparison; this section is the end-to-end check that the two-condition path works, and its
single LLM-proposed design at a 15-minute cap is not a baseline for anything.

### 3.5 What standardising the loss per condition actually changed

§3.2(g) asked for the loss to be standardised per condition and said nobody had measured
whether it moves the contrast on *this* pair. This is that measurement.

**The design.** `scratchpad/dec24/yd232_std_ab.sbatch`, submitted four times: `{auto, off}` ×
`{D=30000, D=100000}`, three seeds each, 2026-12-24, one MIG slice per arm. The instrument is
`bench33_yeast.py` and **not** the architecture loop, deliberately: the loop's designs are
LLM-proposed and differ between runs, so "with" and "without" would not be the same model.
Here the architecture (`dream_rnn`, 4,199,810 parameters at two outputs), the corpus, the
recipe (`e60`) and the three seeds are identical across arms and **one bit** differs. Read
back by `scratchpad/dec24/yd232_report.py`, which recomputes `r²_diff × var(diff)` from each
model's saved prediction arrays and fails if the meta disagrees with the recomputation
(`fail=0` on all twelve), and which takes `n_out`, the validation column count, the label
source and the loss weights from the artefacts rather than from the launcher.

Every model: `label_source=measured`, `n_out=2`, `val_cols=2`, `var(diff)=7.5406` on the
validation set. Best epoch was 57–60 of 60 everywhere, so **`e60` is budget-limited, not
converged** — both arms equally, which is what the comparison requires.

**D = 30,000** (mean ± sd over 3 seeds):

| endpoint | unweighted | standardised | Δ |
|---|---|---|---|
| val r (mean of conditions) | 0.8026 ± 0.0101 | 0.8077 ± 0.0018 | +0.0050 |
| r, glucose | 0.7790 ± 0.0103 | 0.7840 ± 0.0017 | +0.0050 |
| r, glycerol | 0.8263 ± 0.0099 | 0.8313 ± 0.0020 | +0.0050 |
| r_diff | 0.2373 ± 0.0669 | 0.3006 ± 0.0202 | +0.0634 |
| **recovered contrast** `r²_diff × var(diff)` | **0.4470 ± 0.2552** | **0.6835 ± 0.0919** | **+0.2365** |
| r²_explained (ranking *and* scale) | 0.0579 ± 0.0345 | 0.0892 ± 0.0127 | +0.0314 |
| calibration slope | 1.1894 ± 0.1048 | 1.1348 ± 0.0485 | −0.0546 |

**D = 100,000** (mean ± sd over 3 seeds):

| endpoint | unweighted | standardised | Δ |
|---|---|---|---|
| val r (mean of conditions) | 0.8714 ± 0.0012 | 0.8710 ± 0.0021 | −0.0004 |
| r, glucose | 0.8419 ± 0.0012 | 0.8412 ± 0.0021 | −0.0006 |
| r, glycerol | 0.9009 ± 0.0014 | 0.9007 ± 0.0021 | −0.0002 |
| r_diff | 0.4092 ± 0.0022 | 0.4111 ± 0.0006 | +0.0019 |
| **recovered contrast** | **1.2627 ± 0.0136** | **1.2742 ± 0.0035** | **+0.0115** |
| r²_explained | 0.1673 ± 0.0018 | 0.1688 ± 0.0005 | +0.0015 |
| calibration slope | 0.9741 ± 0.0062 | 0.9713 ± 0.0111 | −0.0028 |

**What it says, in three readings, none of them "it helped".**

1. **It does not change how well the levels are predicted.** +0.0050 at 30k is half the
   unweighted arm's own seed sd (0.0101); −0.0004 at 100k is nothing. That is the expected
   result and it is the *reassuring* one: the weights are 1.0254 / 0.9746, which moves each
   column's share of the loss from 48.8 / 51.2 to 50.1 / 49.9. A 1.2-point rebalance cannot
   buy level accuracy and did not.
2. **The contrast moves in the right direction at both sizes, and at neither size by more
   than the unweighted arm's own spread.** +0.2365 at 30k against a control sd of 0.2552;
   +0.0115 at 100k, which is 0.9% of the level, against a control sd of 0.0136. On the means
   alone, three seeds cannot separate this from noise, and it would be dishonest to report
   it as a gain.
3. **The thing that does move, consistently, is the seed-to-seed SPREAD of the contrast**:
   sd 0.2552 → 0.0919 at 30k (2.8×) and 0.0136 → 0.0035 at 100k (3.9×). The 30k control's
   spread is one bad seed — `r_diff` 0.1854 and 0.2137 against 0.3127 — i.e. a seed whose
   difference head came out much worse, which is a mild version of exactly the yl151 failure
   mode. **Treat this as suggestive, not established:** with three seeds an sd ratio of
   2.8 is a variance ratio of 7.8 on 2 and 2 degrees of freedom, well short of significant,
   and at 100k the spread of the *levels* went the other way (0.0012 → 0.0021).

**The decision this supports.** Keep it on by default, because it is free, because it makes
the loss invariant to the per-condition scale for the next pair and for any
level/difference parameterisation (where the imbalance is ~2× rather than 5%), and because
nothing got worse. **Do not bill it as a contrast improvement**, and do not expect it to
substitute for selecting on the contrast (§3.2h) — the whole effect here is smaller than one
seed.

Eval-panel deltas are in the same place: everything within ±0.04, the largest being
`low_expression` (+0.0399 at 100k, +0.0032 at 30k) and `motif_tiling` (+0.0137 / +0.0085),
on classes whose seed noise this design does not measure. Nothing there is a result either.

---

## 4. Track A — yeast architecture search

### 4.1 Order of work

Steps 1-3 of the original list are **done** (§3.1), so the order of work is now short:

0. **Decide what the search selects on**, before you spend a GPU-month optimising the other
   thing. The loop currently ranks designs on the mean per-condition validation r and
   *reports* the contrast (§3.2h); if the deliverable is the contrast, that is the number to
   rank on, and it is one line in `arch_autoresearch.py`. This is the **only** one of the two
   §3.2 loss/objective items still open: the loss *is* now standardised per condition, and
   §3.5 measures what that did: **nothing to the levels and less than one seed's spread to
   the contrast**, for a reason the variances make obvious (the two columns differ by 5%).
   Do not read the loss change as having moved the objective — it did not, and it is not a
   substitute for moving it.

   The label question underneath it is **settled**: the search trains on the measured de Boer
   values, not on oracle predictions. See the start-here block for why, and note the
   consequence — a search result and an in-silico (oracle-labelled) result are not a
   like-for-like comparison and must not be put in one table without saying so. The
   `label_source` field on every artefact is how a reader tells them apart.
1. **Measure the yeast noise floor first.** Replicate cells of one configuration — same shape,
   same corpus, different seed. §1.2 says you need them as the denominator anyway, and §5.3's
   human numbers do not transfer. Without them no yeast difference can be called.
2. **Re-measure the time budget** ([§1.5](#15-time-caps-must-scale-with-d-and-with-the-gpu))
   with `scripts/analysis/cap_audit.py` on yeast metas, and edit `albench/core/time_budget.py`
   and nothing else. Its constants are human-K562-fitted and yeast runs ~10x slower per
   sequence from a base of 600k.
3. **Pick the quality floor from the yeast validation distribution**, not by copying 0.95 from
   K562. The reference point: a 2-epoch smoke of DREAM-RNN on 30k reaches validation r 0.43,
   and the oracle itself reaches 0.9647 on the DREAM test set.
4. **Then search.** Vary corpus, then size. No loop-shape arms. If the machine has the room,
   run the second *algorithm* rather than a second shape of the first
   ([§4.5](#45-running-both-loops)).

Still open before step 4 can cover the arm you most want: there is no yeast `genomic`
reservoir (§3.2c), so a reservoir comparison is currently `random` plus four generated
strategies, with `random` as the base and the from-scratch control.

### 4.2 Running the loop

The command below is the one that was run (at `--rounds 1 --per_round 1 --D 30000` on a MIG
slice) to produce §3.3, with the sizes a real wave wants:

```bash
.venv/bin/python -m albench.arch_search.arch_autoresearch \
  --task yeast \                                      # NOT optional: the default is human K562
  --D 600000 --out_dir <out> \                        # no --reservoir_cache: see below
  --rounds 12 --per_round 4 \
  --max_params 4000000 \                              # lighter students are the priority (§1.4)
  --elites 0 \                                        # loop shape is a spent axis (§1.1)
  --requeue --resume                                   # survive slow_nice preemption
```

With no `--reservoir_cache` the loop takes `pair_GluGly_d{D}.npz` from the `yeast_corpus`
asset — measured, two conditions — and prints the path it took. Pass one explicitly for any
other corpus. For a single-condition arm — pretraining, or a comparison with the published
DREAM challenge — point it at `outputs/yeast_corpus/random_d600000.npz`; nothing else
changes.

Six things the yeast path does that are worth knowing before you hit them:

- **The pool decides the shape, and everything else follows it.** `--n_out` defaults to the
  corpus's label-column count, and with no `--val_cache` the loop takes the yeast validation
  asset with the same column count (`val_glugly20k.npz` for two, `val_dream20k.npz` for one).
  It prints which one it took. It never falls back to the human chr19/21/X default. Pass a
  mismatched pair, in either direction, and it is refused by name before a GPU is touched —
  that guard exists because a 2-column run once validated against a 1-column cache and every
  model died mid-training on a broadcast error whose message named only the set's size.
- It **refuses to start** with `--flank_ctx`/`--shift_max`. Those are the human input standard
  (20 real plasmid bases each side of a 200-bp insert); the yeast construct has 223 real bases
  in total. See `albench/yeast/standard.py`.
- It **checks the label stamp** itself. A yeast corpus carries `deboer_measured`,
  `dream_measured` or `yeast_dream_rnn_ye43_10fold`; a human `oracle_v3` pool is refused by
  name. You do **not** need `HP_ALLOW_UNSTAMPED` — the human guard is not on this path at all.
- It **trains on measured labels unless told otherwise**, and will not mix the two kinds by
  accident. `--label_source` is `measured` by default and `oracle` for an oracle-labelled
  pool; the corpus must carry what the run asked for, the validation set must come from the
  same source, and a second run cannot add models of the other source to an `--out_dir` that
  already holds some (`label_source.json` records it). An oracle-labelled *generated* pool
  has no oracle-labelled validation set — the only yeast validation sets are measured — so
  that combination is a real case and is allowed with `--mixed_label_sources`, which stamps
  every artefact `label_source='mixed(train=oracle,val=measured)'`, a value no filter for
  `measured` or `oracle` will match.
- It **balances the loss across conditions** by default (`--loss_standardize auto`), weighting
  each condition by 1/var of its training column with the weights rescaled to mean 1, and
  refuses to add models to an `--out_dir` that was started the other way
  (`loss_standardize.json`). Best-epoch selection uses the same weighting as the loss, so
  `val_mse` in a weighted run is the weighted one and the meta says `val_mse_is_weighted`.
  §3.5 is what it changed.
- `task`, `input_length`, `n_out`, `test_scored_column`, `val_contrast_recovered`,
  `label_source` and `loss_standardization` are **stamped into every model's meta**, so which
  organism, how many conditions, which column the panel scored, how much contrast was
  recovered, which kind of label produced it and under which loss are all answerable from the
  artefact rather than from the launcher.

A two-condition run scores **the mean r over conditions, the r of their difference, and the
absolute recovered contrast `r2_diff x var(diff)`**, and the proposer is told so. The
difference has far less variance than either column, so it is not recoverable from the two
column rs and has to be computed in the loop or not at all. Selection is still on the mean
column r — see §3.2(h), which is a decision to make before the first real wave.

The proposer is a CLI and **a compute node does not have it on PATH**. Without the block below
every round reports `FileNotFoundError: 'claude'`, is skipped, and leaves no file behind — the
failure §1.6 warns is invisible in the artefacts:

```bash
export LLM_MODEL="${LLM_MODEL:-claude-opus-4-5}"
export PATH="$HOME/.local/bin:$PATH"
command -v claude >/dev/null || { echo "claude CLI not on PATH"; exit 1; }
```

Useful environment switches (all read back by `ar195_verify.py`): `AL_RC_MODE`, `AL_PRECISION`,
`AL_ONECYCLE_FULL`, `AL_PATIENCE`, `AL_EMA`, `LLM_MODEL`.

### 4.2b Training one student without the loop

To train a reference student, or any architecture file defining a `Net`, on a yeast corpus:

```bash
# the default: glucose/glycerol, two outputs, the matching validation set
.venv/bin/python scripts/yeast/bench33_yeast.py \
  --D 600000 --arch dream_rnn --cfg e150 --seeds 0=123456,1=654321

# single condition, still supported
.venv/bin/python scripts/yeast/bench33_yeast.py \
  --D 600000 --arch dream_rnn --cfg e150 --seeds 0=123456 --family random
```

`--arch` takes `dream_rnn`, `dream_attn`, `legnet` or a path to a file defining `Net`. All
three reference architectures take `n_out` and are built with the corpus's column count; a
`Net` from elsewhere that returns the wrong width fails on a two-row forward pass *before*
the optimiser exists, in a message naming both shapes. (Until 2026-12-24 all three had
`nn.Linear(..., 1)` hard-coded, so a two-condition run died on `shape '[512, 2]' is invalid
for input of size 512` on its first batch, and `dream_attn`'s positional embedding was fixed
at the human 240 so it could not run on yeast at all.)

`--family` picks the corpus family inside the `yeast_corpus` asset when `--corpus` is not
given; it defaults to `pair_GluGly`. `--val` defaults to the validation asset matching the
corpus's column count, and a mismatched one passed explicitly is refused. It writes the same
artefacts the loop does, so `ar195_*` read both, and it refuses to run if the corpus contains
any eval-panel sequence.

It takes the same two label/loss flags as the loop, spelled for this CLI:
`--label-source {measured,oracle}`, `--allow-mixed-label-sources`, and
`--standardize-loss {auto,on,off}`. `--standardize-loss` other than `auto` puts the run in
its own output directory (`…_stdoff`), because two students with the same name, the same
corpus and different losses are not a seed pair — which is how the A/B in §3.5 avoided
overwriting half of itself.

### 4.3 Analysis, in the order it should be run

```bash
A=scratchpad/dec23
.venv/bin/python $A/ar195_verify.py    '<out>/cell_*' --n_out 2 --logs '<logs>/*.log'
.venv/bin/python $A/ar195_truncation.py '<out>/cell_*'            # who ran out of clock, params vs r
.venv/bin/python $A/ar195_axes.py       '<out>/cell_*' --min_r <floor>   # which axis decorrelates
.venv/bin/python $A/ar195_diversity.py  '<out>/cell_*'            # ensemble value, vs the REPLICATE floor
```

Run them in that order. `ar195_axes` and `ar195_diversity` are meaningless until `ar195_verify`
says the cells are what the launcher claimed, and `ar195_truncation` says which ones converged.

`ar195_verify` reads the input standard **per task** off the cell's own `task` field, so it
checks the human standard on a human cell and the yeast one (not wide, `flank_ctx/shift_max`
both −1, `seq_len 150`) on a yeast cell. It also reports the contrast endpoint and fails a
two-condition cell that never computed one. All four tools read yeast cells unchanged.

Two yeast-specific artefact checks, which read the arrays rather than the metas:

```bash
.venv/bin/python scratchpad/dec24/yd207_check.py '<out>/cell_*' --n_out 2
```

asserts `task=yeast` and `input_length=150`, requires each meta's `n_out` to equal the
validation column count read out of `labels.npz`, **recomputes** the per-condition r and
`r2_diff x var(diff)` from the prediction arrays and checks the meta's own figure against
that recomputation, confirms the eval classes are the DREAM panel and not the 18 K562 sets,
and refuses a constant prediction array. `scratchpad/dec24/yd203_check.py` is its
single-condition predecessor and ravels, so do not point it at a two-output cell.

### 4.4 Done, for Track A

- A yeast student harness exists, its constants live in one file, and `ar195_verify.py` passes on
  a cell produced by it.
- The time budget has been re-measured on yeast metas, and `cap_hit` is false for ≥90% of models in
  a wave.
- A corpus axis has been run with replicate cells as the denominator, and the result is reported as
  Δ against the **replicate** floor, not against within-cell pairs.
- An accuracy-per-parameter table exists, and the recommended student is the lightest model within
  noise of the best, not the best.

### 4.5 Running both loops

There are **two** architecture searches you can run on this problem, and running both is the one
search-side thing our measurements say is worth buying.

| | our loop | evoloop |
|---|---|---|
| what it is | `albench/arch_search/arch_autoresearch.py` | an open-source AutoResearch loop, `https://github.com/cameo-db/evoloop` (MIT, © 2026 Peter Koo); docs at `https://evoloop.readthedocs.io` |
| how it proposes | 1,594 distinct ideas across 1,611 models: ~100% new approaches, ~0% refinement | lineages / MAP-Elites / tournament / Pareto / hill climbing, with an analyst and a strategist steering between new designs and edits |
| how to run it | [§4.2](#42-running-the-loop) | `evoloop_search/README.md`, which is our adapter for it |
| what trains the design | `albench.yeast.harness.train_student` | **the same function** — that is the point |

[§1.1](#11-loop-shape-does-not-matter-corpus-does) measured loop *shape* at −0.0005 against a
replicate baseline, so width/depth/elites/persona arms are a spent axis. Two different
**algorithms** are not that: in the reference search on the human version of this task every one
of the top 20 designs was 4–12 single-change edits deep from a seed, while all 26 of its
from-scratch attempts came out `worse` or `no_change`. Refinement is the half of a search our loop
has never run. Whether it pays here is open, and it is answerable for the price of one search.

**Run them as two independent instances**, not as one experiment with a switch: separate folders,
separate run names, the same corpus, the same validation cache, the same allowance and the same
quality floor. Both write the bench33 artefact layout, so `ar195_truncation` / `ar195_axes` /
`ar195_diversity` read the two side by side with no conversion step ([§4.3](#43-analysis-in-the-order-it-should-be-run)).

### What a design costs

Per design, the GPU cost is **the same for both loops by construction**, because the evoloop
evaluator calls our trainer. So one number sizes both:

| | measured |
|---|---|
| our loop, one human model at D=300k | **~120 min on an H100**, ~585 min on a V100 |
| the scaling that produced it | budget ∝ `D^0.87`; 45 H100-minutes at D=100k; GPU factors H100 1.0 / V100 5.0 / MIG 8.0 (`albench/core/time_budget.py`) |
| yeast | **not measured.** ~10× mammalian per sequence, from a base of 600k rather than 300k. [§1.5](#15-time-caps-must-scale-with-d-and-with-the-gpu) says to re-measure the constants with `scripts/analysis/cap_audit.py` before you size anything, and that is the first thing to do here too |

evoloop costs agent dollars on top. Measured on five real agent-backed searches of exactly this
kind on our cluster (`scratchpad/dec24/ev210_cost_summary.py` re-reads them):

| run | evaluations | agent calls | agent cost | per design | median GPU min/design |
|---|---|---|---|---|---|
| `evo_cc24` | 24 | 39 | $9.23 | $0.38 | 1.0 |
| `evo_cc24_r2` | 24 | 30 | $10.87 | $0.45 | 1.4 |
| `evo_cc24_r3` | 24 | 29 | $10.44 | $0.43 | 1.8 |
| `evo_lin24` | 24 | 29 | $9.16 | $0.38 | 0.9 |
| `evo_cc52` | 49 of 52 | 59 | $21.01 | $0.43 | 1.0 |

So **$0.38–0.45 per design, about $40 per 100**, capped by `budget.model_dollars`, which pauses
the search rather than overrunning it. `evoloop plan` estimates the figure before you confirm;
the estimate is documented as right to within about a factor of two.

**Read that last column before you copy the conclusion.** Those five runs were human `D=10,000`
with an 800-step allowance: about **one GPU-minute per design against about $0.40 of agent time**,
so the agent cost roughly 25× the compute and the search was bound by the LLM session limit, not
by hardware. `evo_cc52` stopped at 49 of its 52 evaluations on exactly that: *"agent calls are
paused for the account's limit — You've hit your session limit · resets 2:20pm"*.

**A real yeast search inverts this.** At `D=600,000` with a full anneal a design is hours, not a
minute, so the GPU is the constraint and $40 per 100 designs is a rounding error. Which regime you
are in decides how you parallelise:

| | small/short evaluations (minutes per design) | a real yeast search (hours per design) |
|---|---|---|
| what binds | the agent quota: one controller writing designs | GPUs |
| so | give evoloop few GPU slots and spend the rest on our loop, which has no agent in its critical path between rounds; stagger the two loops' starts, or give one an API key of its own | run both loops at once and fill the queue; a shared subscription is not the problem |

Pilot at the small end to shake out the plumbing, then size the real wave from `cap_audit.py` on
your own GPU — not from the table above.

### Capacity tiers

Pick the row that matches the machine you have. `H` is the measured per-design hours from
`cap_audit.py` on *your* GPU; wall-clock per search is roughly `evaluations × H / GPUs`, plus
queue time and (for evoloop) agent latency.

| GPUs | what to run | evaluations each | what you can conclude |
|---|---|---|---|
| **~4** | **our loop only**, one corpus, plus 2–3 replicate cells of one configuration | 24–40 | the replicate noise floor, and an accuracy-per-parameter table. Not a corpus comparison and not an algorithm comparison |
| **~8–12** | both loops on **one** corpus, same budget, plus 2 replicate cells of each | 24 each | whether the two searches find models that fail differently — the algorithm question, with a floor under it |
| **~40** | both loops × **2 corpora** × 2–3 replicate seeds | 24–60 each | the corpus axis (the −0.2527 one) *and* the algorithm axis, each with its own replicate floor |

**What to cut first, in order.** Cutting from the top of this list costs you the least:

1. **Loop-shape arms.** Already zero. Keep them there.
2. **Extra sizes of the same corpus** (−0.0533) before extra corpora (−0.2527). Size is the
   cheaper half of the same effect.
3. **Evaluations per search.** All four of our 24-evaluation runs had a family established by the
   end; 24 is a usable search, 12 is not.
4. **The second algorithm.** Cut evoloop before you cut the replicate cells — a comparison with no
   floor under it is not a result, and [§1.2](#12-the-baseline-matters-more-than-the-effect) is
   where we published a false positive by doing exactly that.

**Never cut:** the replicate baseline, the quality floor ([§1.3](#13-a-quality-floor-is-mandatory-not-hygiene) —
without one, the most "complementary" models are simply the unconverged ones), or the length of
the anneal. A one-cycle schedule stopped before it anneals is not a cheap run, it is an
uninterpretable one.

### Two things that bite when evoloop is set up

- **One environment, or two.** evoloop's controller needs only `pyyaml`; the evaluator needs this
  repository and torch. The simplest arrangement is to `pip install -e` evoloop into the same
  environment the students train in. If you keep them apart, the site file's `setup:` lines must
  activate the **training** environment, because that is what runs `python adapter/run.py`.
- **The yeast evaluator does not resume.** `train_student` keeps no checkpoint, so a preempted job
  is lost work rather than paused work. Give yeast jobs a time limit that fits a whole run and keep
  the yeast search off preemptible queues. (The K562 evaluator does resume, so a short limit there
  is the better choice — it starts sooner on a busy cluster.)

---

## 5. Track B — reservoir × acquisition, from the full base

### 5.1 The shape of the experiment

The registered-report regime (regime *c*, "from the full base") is: start from the **full base
training set**, add each strategy's sequences on top, select once. Human: 300k Gosai genomic → add
150k. Yeast: 6M random promoters → add 30k–1M. Secondary regimes are "from a small base" (30k
human, 600k yeast) and "from scratch".

The human reference implementation of exactly this is `scratchpad/nov25/ac61_start300k.sbatch`.
Its shape is worth copying wholesale:

```
seed 300k  →  select 150k from a candidate pool by rule M  →  train student at D=450k
                                                          ↑
              plus a MATCHED FROM-SCRATCH CONTROL: 450k of the reservoir's own
              nested prefix, no acquisition at all.
```

**The control is the experiment.** Without it, "acquisition reaches 0.88" cannot be separated from
"150k more sequences reaches 0.88", and that is the only comparison that decides anything.

**Track B runs on ORACLE labels, and the architecture search does not.** A generated sequence
has no de Boer measurement, so anything added on top of a base has to be labelled by the ye43
oracle — which also means a Track B result in yeast is currently about the *single-condition*
objective (§3.2c). Track A trains on the measured glucose/glycerol pair instead, for the
reasons in the start-here block. The two are therefore **not** like-for-like and must not
share a table without saying so; every artefact carries `label_source`, so which it was is
answerable from the file. Within Track B, an oracle-labelled pool validated against a
measured yeast validation set is the one legitimate mix, and it needs
`--mixed_label_sources` / `--allow-mixed-label-sources`, which stamps it
`mixed(train=oracle,val=measured)`.

The in-repo pieces:

```bash
# 1. select
.venv/bin/python -m albench.acquisition.run_al \
  --pool <candidate pool .npz> --seed-size 300000 --cap 800000 \
  --bank <dir of .pt checkpoints> --method <rule> --select 150000 --seed 0 --out <sel.npz>

# 2. train the student on the selection, and again on the matched prefix control
.venv/bin/python scripts/program_oct22/bench33_legnet.py \
  --D 450000 --cfg e300_wd05 --seeds 0=...,1=...,2=... --ctx 20 --save-weights \
  --pool <sel.npz | nested prefix .npz> --out-root <out>
```

Step 2 above is the **human** harness. The yeast equivalent is
`scripts/yeast/bench33_yeast.py` (§4.2b); the matched from-scratch control is a nested prefix
of `outputs/yeast_corpus/random_d*.npz`, which exists at every size up to 1M today and up to
6,065,325 rows with a rebuild.

### 5.2 What the human wave already decided — do not re-run these on yeast blind

These are human results. Treat them as **priors to test cheaply**, not as conclusions to assume.
Whether they transfer is itself one of the open questions.

- **The reservoir matters ~4x more than the acquisition rule.** OOD swing +0.176 (reservoir) vs
  +0.048 (rule), and the rule's gain *shrinks* as the reservoir improves.
- **Lever order: composition > rule > size.** Composition alone reproduces 93–127% of the
  600k→10M gain on most endpoints — but only **33%** of it OOD. Composition and size are
  substitutes.
- **Proportions matter as much as membership.** At 300k, OOD ranged 0.631–0.686 across mixtures of
  the *same* six reservoirs — comparable to the entire size effect. Genomic-heavy is the worst tilt.
- **Only 2 of 6 reservoirs are load-bearing at the margin.** Leave-one-out OOD deltas: random
  −0.0285, motif_shared_core −0.0277, evoaug −0.0188, mutagenesis −0.0149, zoonomia_orthologs
  −0.0073, motif_ct_enriched −0.0034. The last two are inside the seed sd. **Solo rank is not
  marginal rank** — ranking reservoirs alone was misleading.
- **A union mix is never best and never bad.** Mixing is the robust choice, not the optimal one.
- **BADGE's fusion is a net loss.** `badge_epistemic_only` > `badge` > `badge_kmeanspp_only` at
  every size (300k OOD: 0.6630 / 0.6365 / 0.5969). The gain is entirely the epistemic weighting;
  the k-means++ half actively hurts. **This is what the controls exist to show** — if you add an
  acquisition rule, add its controls at the same time.
- **Epistemic's gain may be an activity effect.** Scoring uncertainty *above the trend at each
  activity level* (`activity_normalized`) gives **0.5369 OOD — below random's 0.5636**, against
  epistemic's 0.6739. Removing the activity correlation does not just erase the advantage, it goes
  negative. The open test is `expected_activity` (rank by predicted activity, no uncertainty term):
  if it ≈ epistemic, the recommendation simplifies to "order active sequences".
- **Growing the pool under an uncertainty rule is itself a mixture change**, so "optimal pool size"
  is ill-posed. Carry two *mixtures*, not two sizes.

### 5.3 Noise floors you need before you call anything

From the human Stage B (74 cells, seed 30k + select 30k, D=60k, 3 seeds):

| endpoint | median between-seed sd |
|---|---|
| genomic | 0.0010 |
| random_32k | 0.0009 |
| sub_high | 0.0011 |
| **OOD** | **0.0105** |

Between-**pool** sd on OOD is **~0.020**, about twice the between-seed sd. **An OOD difference under
~0.04 needs 3 independently generated pools to call.** Also: a re-run on the *same* pool is nearly
as variable as a new pool, so a single run pair proves nothing. Measure the yeast equivalents of
these before interpreting a yeast ranking.

### 5.4 Yeast-specific blockers for Track B — what is left

Closed since this document was first written:

- ~~No yeast student~~ — `scripts/yeast/bench33_yeast.py` (§4.2b), artefacts in the layout the
  shared analysis tools read.
- ~~No yeast base pool at 600k/6M~~ — `pair_GluGly_d*.npz` (the default, two conditions, up
  to 600k of 991,117 available) and `random_d*.npz` (one condition, 30k to 1M built,
  6,065,325 available), both nested with measured labels. Built on CPU in minutes by
  `scripts/yeast/build_yeast_corpus.py`, because the base corpus is real measurements and
  needs no oracle at all.
- ~~No two-condition validation set, so no arm could be selected on the contrast~~ —
  `val_glugly20k.npz`, built by the same command, audited at 0 exact and 0 one-substitution
  overlaps (§2.4).
- ~~Pools must be nested~~ — they are, and the builder asserts it rather than assuming it.
- ~~Half the machinery is not in git~~ — `retrain_top8.py` and the stage B/C manifests are in
  `scratchpad/nov25/` now.

Still open:

1. **No yeast `genomic` reservoir**, and 4 of 9 reservoir strategies are unavailable for yeast
   (§3.2c). A reservoir comparison today is `random` plus four generated strategies. The human
   headline — the reservoir matters ~4x more than the rule — was measured against a genomic
   baseline, so it is not the same comparison.
2. **The yeast noise floors are unmeasured** (§3.2d). Until they are, a yeast ranking cannot be
   called. In human, an OOD difference under ~0.04 needed 3 independently generated pools; the
   yeast panel has no OOD endpoint at all (§3.2a), so work out which of its classes is the
   noisy one before leaning on it.
3. **An acquisition bank for yeast.** `run_al` scores candidates with a bank of trained
   students (`--bank <dir of .pt>`); `bench33_yeast.py --save-weights` writes them, but no
   yeast bank has been trained yet. That is the next thing Track B needs and it is ordinary
   GPU time, not new code.
4. **The two-condition pool caps at 991,117 rows, and the generated reservoirs are
   single-condition.** A generated yeast sequence has no de Boer measurement, so a
   two-condition label for it would have to come from an oracle trained on the pair — which
   does not exist; the ye43 DREAM-RNN oracle predicts one condition. So a reservoir × acquisition
   comparison **on the contrast objective** cannot be run today at all, whereas the same
   comparison on the single-condition objective can. Say which one a Track B result is about.

## 6. Data: where it is, and where it came from

**Corrected 2026-12-24, by measurement.** An earlier version of this section credited *both*
yeast datasets to the DREAM 2022 Zenodo release. That cannot be right: the DREAM release ships
one expression column, so it cannot be the source of a glucose/glycerol pair. The two datasets
are different releases, from different papers, five years apart, and the carbon-source files
are the older one. The evidence is in §6.5; the attributions below are what it supports.

### 6.1 The DREAM 2022 release — the bulk training data, the oracle, and the eval panel

**Zenodo 10633252**, "Random Promoter DREAM Challenge 2022: Predicting gene expression using
millions of random promoter sequences", deposited by A. M. Rafi (UBC), 16 Feb 2024.
DOI 10.5281/zenodo.10633252. The challenge it accompanies is Rafi et al., *Nature
Biotechnology* (2024), "A community effort to optimize sequence-based deep learning models of
gene regulation" — the paper whose Prix Fixe models (DREAM-RNN, DREAM-Attn) this repo uses as
reference architectures.

`train.txt` holds 6,739,258 random 80-bp promoters in the pTpA construct padded to 150 bp,
with mean expression by YFP cell sorting; `filtered_test_data_with_MAUDE_expression.txt` holds
the 71,103-sequence test set covering random, native, designed-high, designed-low, SNV-pair,
motif-perturbation and motif-tiling classes.

**One condition.** Every row carries a single expression value. This release is the source of
the oracle, the base corpus and the eval panel — and of nothing two-condition.

On the CSHL cluster, under `/grid/wsbs/home_norepl/christen/ALBench-S2F/data/yeast/`
(gitignored — `/data/yeast/` is in `.gitignore`):

```
train.txt                                       691 MB   bulk training rows (binned)
val.txt                                          77 MB
filtered_test_data_with_MAUDE_expression.txt    8.8 MB   the 71,103 test sequences
test_subset_ids/   {all_random,all_SNVs,challenging,high_exp,low_exp,
                    motif_perturbation,motif_tiling,yeast}_seqs.csv
test_sets/         {genomic,random,snv}_oracle.npz
eval_classes_v2.npz / .json                              the class map used by the panel
oracle_folds_v2.npy / .json                              10-fold split for the oracle
```

Plasmid context: `data/yeast.py` holds the single source of truth (`YEAST_FLANK_5` 54 bp,
`YEAST_FLANK_3` 89 bp, with 17 bp / 13 bp already embedded in each row). These were **verified
against the raw file**: 100.00% of 400,000 sampled rows match. An older pair of literals in
`experiments/exp1_1_scaling.py` matched **0.00% at both ends** — a different construct entirely —
and has been removed. Anything that re-attaches full flanks **must strip the overlap** or it
duplicates them.

### 6.2 The condition-pair data — de Boer et al. 2020, GEO GSE104878

**De Boer, Vaishnav, Sadeh, Abeyta, Friedman & Regev, "Deciphering eukaryotic gene-regulatory
logic with 100 million random promoters", *Nature Biotechnology* 38:56–65 (2020),
doi:10.1038/s41587-019-0315-8. Data: NCBI GEO series GSE104878.**

That paper's pTpA library — a random 80-mer between an upstream poly-T and a downstream
poly-A — was grown in three carbon sources: glucose, galactose and glycerol. Those three
measurements are the condition pair; this is a different release, from a different paper, five
years before the DREAM challenge in §6.1.

Staged on the CSHL cluster at `/grid/koo/home/christen/nov25_extra/yeast_deboer/`, declared as
the `yeast_deboer_conditions` asset. The three source files are the GEO supplementary files,
**byte for byte** (§6.5):

| our name | GEO supplementary file | bytes |
|---|---|---|
| `Glu.txt.gz` | `GSE104878_20160609_average_promoter_ELs_per_seq_pTpA_ALL.shuffled.txt.gz` | 925,992,662 |
| `Gly.txt.gz` | `GSE104878_20161024_average_promoter_ELs_per_seq_3p1E7_Gly_ALL.shuffled.txt.gz` | 472,480,239 |
| `Gal.txt.gz` | `GSE104878_20161024_average_promoter_ELs_per_seq_3p1E7_Gal_ALL.shuffled.txt.gz` | 574,882,339 |

Re-download from `https://ftp.ncbi.nlm.nih.gov/geo/series/GSE104nnn/GSE104878/suppl/`.

**`Glu` is our label, not the file's.** The glucose file is GEO's `pTpA_ALL.shuffled`; only
the galactose and glycerol files name their condition. Glucose is the condition the pTpA
library was grown in for that experiment, so the name is right — but it is a name we added,
and §2.2 already records what happens when two files are reasoned about by their labels.

`*.seq` and `*.sorted` are intermediates. The `pair_*.tsv` files are inner joins on sequence,
`sequence<TAB>exprA<TAB>exprB`, one row per sequence measured in both conditions:
`pair_GluGly.tsv` (127 MB, 1,013,124 rows — **the pair the study uses**), `pair_GalGly.tsv`,
`pair_GalGly_full.tsv` (3,000,000 rows), `pair_GluGal.tsv`.

**Rebuilding them.** `scripts/yeast/build_condition_pair.py --a Glu.txt.gz --b Gly.txt.gz
--out pair_GluGly.tsv` (the `--b` side is held in memory, so pass the smaller file there;
~32 GB, CPU, about an hour). Until 2026-12-24 that script did not exist, although this asset
had told readers to use it for weeks — the TSVs were made once by hand with `sort`/`join`.

**It reproduces the original to 99.82%, and the 0.18% is the data, not the join.** Measured:
1,013,119 of the original's 1,013,124 rows are shared, **0 rows are in the original and not
the rebuild**, 570 extra rows appear, and **1,805 shared rows carry a different value**. Every
one of those is a sequence the source file gives *two different measurements for* — e.g. a
glycerol value of 13.92 in one row and 14.0 in another — so which number ends up in the pair
depends on which duplicate row the join keeps, and the two constructions keep different ones.
The script reports agreeing and disagreeing duplicates separately for exactly this reason, and
does not average them: averaging two rows that disagree hides the disagreement. The corpora
on disk were built from the **original** TSV; a rebuild is comparable with it to within that
0.18%, not identical to it.

### 6.3 Vaishnav 2022 complex/defined — and what it actually is

`/grid/koo/home/christen/vaishnav2022/` — downloaded 2026-12-16, with the authors' `README.md`
and a `download.log`: `complex_media_training_data_Glu.txt` (3.6 GB),
`defined_media_training_data_SC_Ura.txt` (2.5 GB),
`S288C_reference_promoter_expression_in_both_media.tsv` (the only genuinely **paired** file,
native S288C promoters in both media), `Native_{complex,defined}.csv`,
`Random_testdata_{complex_media.txt,defined_media.csv}`.

**Corrected 2026-12-24.** This section used to warn that their `Glu` and our `Glu` were
"different experiments on a different axis" and must not be pooled. **They are the same
measurement.** Of 3,000,000 sampled sequences, 3,000,000 are shared; on the shared rows the
correlation is 1.0 and every value is identical to the last digit; and their rows carry the
same construct context (100% start with the 17 bp 5' prefix and end with the 13 bp 3' suffix,
median length 110). Vaishnav's "complex media" training data **is** the de Boer 2020 pTpA
glucose library, GSE104878's `pTpA_ALL.shuffled`.

What this changes, and what it does not:

* The **decision stands**. Glucose/glycerol recovers 1.433 of absolute contrast against
  complex/defined's 0.248, and that is measured, not inferred from provenance.
* The **reason given for it was wrong**, so do not repeat it. Complex-vs-defined is de Boer
  glucose against Vaishnav's SC_Ura, which shares one arm with glucose/glycerol rather than
  being a disjoint axis. Anyone reading the old warning would have drawn the opposite
  conclusion about which comparisons are independent.
* Any analysis that treats the two as independent datasets is **double-counting**. In
  particular the complex and defined training sets are not two draws from one random library:
  one of them is a library we already hold.

Tool: `scratchpad/dec24/yd201_glu_identity.py`.

### 6.4 Built yeast corpora and pools

**Nested corpora with measured labels** (built 2026-12-24, CPU only, no oracle in the loop),
`outputs/yeast_corpus/`, the `yeast_corpus` asset:

```
pair_GluGly_d{30000,100000,300000,600000}.npz   THE DEFAULT. (D, 2) labels, de Boer Glu/Gly,
                                                stamped `deboer_measured`
val_glugly20k.npz                               THE DEFAULT validation set. (20000, 2),
                                                asset `yeast_pair_val_cache`
random_d{30000,100000,300000,600000,1000000}.npz  one condition, DREAM train.txt,
                                                stamped `dream_measured`
val_dream20k.npz                                single-condition validation, asset
                                                `yeast_val_cache`
```

Every size is a prefix of the next and that is asserted at build time, not assumed. All of
them are deduplicated and exclude the eval panel and every validation set by sequence, after
the 150 bp normalisation. Ceiling available for a larger rung: **6,065,325** unique usable
`random` rows, and **991,117** `pair_GluGly` rows after the 22,000-row validation carve (of
1,013,117 unique). Rebuild or extend with `scripts/yeast/build_yeast_corpus.py`; rebuilding
the pair is deterministic — the 2026-12-24 rebuild produced row-for-row and label-for-label
identical corpora at all four sizes, with only the stamp changed.

The two condition columns, measured on `pair_GluGly_d600000`: glucose mean 9.361 sd 4.142,
glycerol mean 9.775 sd 4.257, r(columns) **0.7802**, `var(diff)` **7.766**. On
`val_glugly20k`: r(columns) 0.7863, `var(diff)` 7.541. That `var(diff)` is the ceiling the
contrast endpoint is a fraction of.

**Generated reservoirs with oracle labels**, `outputs/grid_pools/yeast_raw/` — 5 files, 30k
each, generation seed 42, stamped `yeast_dream_rnn_ye43_10fold`:
`{random, random_gc_sweep, motif_shared_core, motif_ct_enriched, motif_syntax_core}__g42__*.npz`.
Two shapes coexist in there and both are handled: the `random*` pools store the full 150 bp
window, the `motif*` pools store bare 80-mers.

**Three label spaces, all stamped.** `deboer_measured` is the de Boer 2020 two-condition
measurement (GEO GSE104878); `dream_measured` is the DREAM 2022 single-condition MAUDE
measurement (Zenodo 10633252); `yeast_dream_rnn_ye43_10fold` is the oracle's prediction.
`albench/yeast/data.py` accepts all three by name and refuses anything else — including a
human `oracle_v3` pool, and including the superseded 6-fold yeast oracle. **You do not need
`HP_ALLOW_UNSTAMPED` for yeast**; the human loader's guard is not on the yeast path at all.

> **Corrected 2026-12-24.** The `pair_GluGly_*` corpora were stamped `dream_measured`, which
> names the Zenodo DREAM release. They are de Boer, GEO GSE104878 — a different library,
> measured in two carbon sources, five years earlier. The labels were always right; the
> record of where they came from was not, and in this repo that record is what a later
> reader uses to decide whether two corpora are comparable at all. They were **rebuilt**, not
> re-stamped: the build is deterministic and the rows came out identical, which is itself the
> evidence that only the provenance changed. If you hold a copy of a `pair_GluGly_*` file
> stamped `dream_measured`, it is pre-correction; the rows are fine, the stamp is not.

### 6.5 How the attribution was established

Not from memory, and not from the file names:

1. Each `*.txt.gz` is the exact byte length of its GEO counterpart, and the md5 of its first
   256 KiB equals the md5 of the first 256 KiB of the GEO file fetched independently by HTTP
   range request. A gzip stream is a byte stream, so that is identity, not resemblance.
2. `pair_GluGly.tsv` has 1,013,124 rows; 20,000 of 20,000 sampled rows carry exactly the two
   values its source files give for that sequence. It is their inner join.
3. 100% of its rows carry the DREAM row context (the 17 bp 5' and 13 bp 3' already embedded),
   so a pair row and a DREAM row encode through the same path.

Tool: `scratchpad/dec24/yd200_provenance.py`; output
`/grid/koo/home/christen/nov25_extra/outputs/yd200/provenance.json`.

---

## 7. House rules that are not obvious (they are all paid for)

- **No absolute paths in `albench/`.** Everything resolves through `albench.paths.resolve()`. The
  one exception is the `fallbacks` tuple, which is explicitly for "this happens to exist on the
  CSHL cluster".
- **Verify with a measurement, not with "it runs".** Silent bugs in this repo's history: a sampler
  that returned 34% duplicate sequences; a declared parameter that was never read; a
  transition/transversion knob that produced half the ratio it was set to; `zoonomia_orthologs`
  pools that were 15.4% exact duplicates at every size; a reservoir drawing 7.37% of its regions
  from validation chromosomes. **All of them ran fine and produced plausible output.** When you
  change a sampler, measure the property you changed.
- **Holdouts are real and must be checked, not assumed.** Human: chr7/chr13 test, chr19/21/X
  validation. Yeast: keep the DREAM test set as its own fold, and — because the target is a
  difference — **hold the condition pair out together**, or a sequence in training for one condition
  and in test for the other leaks the thing being predicted (`scratchpad/nov25/yeast_ladder.py`
  does this correctly).
- **Reservoirs are generated at 1M+ scale.** A per-sequence Python loop that is fine at n=1,000 will
  not finish at n=1,000,000. Vectorise.
- **Parameters get stamped into output artefacts.** Do not remove that; we have been burnt by caches
  whose provenance was unknowable.
- **Declare every knob in `params` with a default and a one-line help string.** If it is not in
  `params`, nobody can sweep it, and sweeping is the whole point.
- **`experiments/` and `scripts/` are legacy.** Kept for reproducibility. Not the API and not a
  style model. New shared code goes in `albench/`.
- **Python ≥3.11**, `from __future__ import annotations`, type hints on public functions, docstrings
  that say *why*. `ruff format . && ruff check .` (pre-commit runs both).

---

## 8. Live state — commands, not numbers

```bash
cd /grid/wsbs/home_norepl/christen/ALBench-S2F     # or your own clone

# which data assets exist, and how to get the ones that do not (9 of them are yeast)
albench doctor

# every strategy and every tunable parameter
albench list
albench list --kind acquisition

# does anything run at all? (needs no data)
albench generate --strategy random --n 1000 --out /tmp/x.npz

# the yeast path, end to end, on one MIG slice: six refusals, the two-condition student on
# its defaults, the single-condition control, a --task yeast architecture cell with neither
# --n_out nor --val_cache given, and both artefact checks
sbatch scratchpad/dec24/yd207_two_condition.sbatch

# the label-source guards: every refusal must FIRE, plus the real per-column variances.
# CPU only -- all of them fail before a sequence is encoded, which is half the point
sbatch scratchpad/dec24/yd231_guards.sbatch

# the loss A/B of §3.5, if you want to re-measure it. One MIG slice per arm; 3 seeds of
# dream_rnn/e60 take ~30 min at D=30000 and ~80 min at D=100000
sbatch scratchpad/dec24/yd232_std_ab.sbatch auto 30000
sbatch scratchpad/dec24/yd232_std_ab.sbatch off  30000
sbatch scratchpad/dec24/yd232_std_ab.sbatch auto 100000
sbatch scratchpad/dec24/yd232_std_ab.sbatch off  100000
.venv/bin/python scratchpad/dec24/yd232_report.py <out_root>   # exits non-zero on a drift

# rebuild the corpora and the two validation sets, and audit the split (CPU, no oracle)
python scripts/yeast/build_yeast_corpus.py --what pair   # the default, + val_glugly20k
python scripts/yeast/build_yeast_corpus.py --what pool   # the single-condition family
python scripts/yeast/audit_split.py --corpus <corpus.npz> --val <val.npz>   # exits non-zero on a leak

# tests (tests/test_yeast_standard.py is the yeast encoder against data/yeast.py)
pytest tests/ -q
python attic/scripts/test_samplers_fast.py  # sampler behaviour against real data (needs assets).
                                            # AGENTS.md still points at scripts/test_samplers_fast.py;
                                            # it was moved to attic/ and the doc is stale.

# the queue, with QOS + GPU type + node
squeue -u $USER -o "%.12i %.22j %.10q %b %.2t %.10M %R"

# how a wave is progressing (per-cell), and whether it is what the launcher claimed
ls -d <out_dir>/cell_*/ | wc -l
.venv/bin/python scratchpad/dec23/ar195_verify.py '<out_dir>/cell_*' --logs '<logs>/*.log'

# QOS caps, so you reason about the real constraint
sacctmgr -n show qos bio_ai,slow_nice format=Name,MaxJobsPU,MaxTRESPU%30,Priority,Preempt,Flags%20
```

**Cluster notes (CSHL):** never compute on a login node — `sbatch` everything, including analysis
(`--qos=cpuq_base --partition=cpuq` for CPU work). The cluster's `python3` is 3.6; use `.venv/bin/python`.
Use `uv run --no-sync python` from jobs and never `uv pip install` while jobs are running. On the
`slow_nice` QOS request an **untyped** `--gres=gpu:1 --constraint=h100` (the typed form charges a
type counter and leaves you with 20 of 40 available H100s); on `fast`/`default`, the typed form is
still right.

**When every GPU queue is full**, which it is whenever a wave is live: `migq` holds 28 H100-NVL
1g.12gb slices (10.8 GB, 3-6x slower than a card) and is usually idle. It accepts QOS
`default`, `fast`, `bio_ai`, `slow_nice`, `cryo` — **not** `mig` — with
`--gres=gpu:nvidia_h100_nvl_1g.12gb:1`. A smoke test belongs there, not on a card. Note that
12 GB is a real constraint: do not hold a training set or an eval class resident on the slice.

---

## 9. How to work here without colliding with us

**Recommendation: fork on GitHub, branch per piece of work, and keep yeast-specific code in yeast
paths.** Concretely:

1. **Fork `trchristensen-99/ALBench-S2F`** rather than taking a branch on it. Our `main` moves
   daily (the dispatcher auto-commits), several long-lived branches are in flight, and a
   `git reset --hard` on a shared clone has already deleted untracked data once. A fork gives you a
   stable base and costs nothing; you open PRs when you want something upstream.
2. **Add us as `upstream` and pull when our work stabilises.** The reservoir and acquisition
   results are still moving; a fork that never pulls diverges from them.

   ```bash
   gh repo fork trchristensen-99/ALBench-S2F --clone
   cd ALBench-S2F
   git remote add upstream https://github.com/trchristensen-99/ALBench-S2F.git
   git fetch upstream && git merge upstream/main     # when you want our latest
   ```

   PRs come back the same way: push a branch to your fork, open a PR against our `main`.
   Because your code lives in `albench/yeast/` and `scripts/yeast/`, those merges touch almost
   nothing we touch.
3. **Branch per piece of work**, named for what it does, not for who you are:
   `yeast-genomic-reservoir`, `yeast-noise-floor`, `yeast-acquisition-bank`.
4. **Keep new code in yeast-specific paths** so merges are trivial:
   - shared, reusable library code → `albench/yeast/` (new package) — this is the only place
     long-lived code belongs
   - runnable pipelines → `scripts/yeast/`
   - experiment-specific, one-off, throwaway → `scratchpad/<your-tag>/` (we use a date dir,
     `scratchpad/dec23/`; anything works as long as it is yours)
   - documentation → `docs/YEAST_*.md`
5. **The four files where a conflict is likely**, so touch them deliberately and in their own small
   PR: `albench/core/paths.py` (asset declarations), `albench/core/registry.py` (the strategy
   table), `albench/core/time_budget.py` (the measured constants), and
   `albench/arch_search/arch_autoresearch.py` (the loop). Everything else is unlikely to collide.
6. **Do not change `albench/arch_search/harness_standard.py`**, the human standard, or
   `albench/yeast/standard.py`, the yeast one. They are standards, not hyperparameters — the
   numbers are only comparable because they are fixed. A run that deliberately differs says so
   with an explicit flag and is not comparable.

If you would rather work directly on our repo than on a fork, ask for a push invite and use branches
only — please do not commit to `main`.

---

## 10. File map

```
docs/YEAST_HANDOFF.md              this file
AGENTS.md                          repo conventions; read it before changing anything
docs/MENU.md                       the student-ensemble menu (human)
docs/TUNED_LEGNET.md               the published MPRA-LegNet reference recipe per size
docs/frontier_session_brief.md     the full project brief, incl. the yeast plan (Oct 22 snapshot)

albench/yeast/                     THE YEAST PACKAGE -- start here
  standard.py                      the yeast input standard, the condition pair, the label
                                   stamps and what each one's SOURCE is (measured / oracle),
                                   and which column the eval panel scores; DO NOT EDIT in
                                   passing
  encoding.py                      vectorised 150-bp window + one-hot, oracle-identical
  data.py                          corpus / validation / eval-panel loaders, label-stamp and
                                   label-SOURCE guards, the default corpus, and the
                                   column-count agreement between corpus and validation set
  harness.py                       train one yeast student (1 or 2 conditions), write
                                   bench33-layout artefacts
albench/core/contrast.py           the contrast endpoint r2_diff x var(diff), shared by both
                                   harnesses and the architecture loop
albench/core/label_scaling.py      per-condition loss weights (1/var, mean 1); §3.2(g), §3.5
scripts/yeast/
  build_yeast_corpus.py            nested corpora + BOTH validation sets from measurements (CPU)
  build_condition_pair.py          join two GEO carbon-source files into pair_*.tsv
  audit_split.py                   exact + one-substitution leakage audit; exits non-zero
  bench33_yeast.py                 the yeast student harness CLI
evoloop_search/                    THE SECOND LOOP (§4.5) -- our adapter, not a copy of evoloop
  README.md                        provenance, licence, install, setup, and what it will not do
  site.example.yaml                a commented site-file template for YOUR scheduler
  yeast/{task.md,brief.yaml,base/model.py,adapter/run.py}    the yeast search folder
  k562/{task.md,brief.yaml,base/model.py,adapter/run.py}     the human sibling
tests/test_yeast_standard.py       the encoder, asserted against data/yeast.py and the oracle
tests/test_yeast_two_condition.py  the column-count refusals, the multi-condition r, and that
                                   the contrast endpoint is absolute rather than a ratio
tests/test_yeast_label_source_and_loss.py  every stamp is classified measured/oracle, an
                                   unknown one raises, a mix is stamped so it cannot pass as
                                   pure, and the loss weights are 1.0 at one output

albench/core/paths.py              asset table, now including 9 yeast assets
albench/core/registry.py           strategy table: name -> factory, adapter, parameters
albench/core/time_budget.py        per-model wall cap, scaled with D and GPU (§1.5); HUMAN constants
albench/core/holdouts.py           chromosome holdouts
albench/task.py                    TaskConfig; knows yeast is 6-channel, 18-bin KL
albench/reservoir/                 samplers (5 of 9 work for yeast -- §3.2c)
albench/acquisition/               acquisition rules + run_al.py (the entry point)
albench/arch_search/
  arch_autoresearch.py             the architecture loop; --task yeast is the yeast data path
  agent_loop.py                    multi-agent proposer/coder/reflector variant (--loop agent)
  harness_standard.py              the HUMAN input standard; DO NOT EDIT for yeast
  flank_context.py, plasmid_flank.py   HUMAN plasmid flanks, 4-channel; not on the yeast path
  val_cache.py                     human validation-cache loader + its guards
  dream_rnn_ref.py, dream_attn_ref.py, mpra_legnet_ref.py   reference Net sources

data/yeast.py                      yeast loader, verified flanks, build_yeast_context
experiments/exp1_1_scaling.py      _load_oracle / _load_yeast_dream_oracle (§2.1)
experiments/train_dream_rnn_oracle.py   yeast oracle training
experiments/scaling_hp_search.py   the human data loaders the arch loop imports for --task k562
scripts/build_pool.py              generate + label one pool (--task yeast --oracle dream_rnn)
scripts/build_yeast_folds.py, build_yeast_eval_classes.py, predict_yeast_eval_classes.py
scripts/pipelines/yeast_oracle.sh  prepare / train / predict / compare / status
scripts/program_oct22/bench33_legnet.py   the HUMAN student harness
scripts/analysis/cap_audit.py      re-measure the time-budget constants
scripts/analysis/eval_yeast_oracle_by_class.py   per-class scoring incl. ref/alt differences

scratchpad/dec24/                  the Dec-24 yeast unblocking work
  yd200_provenance.py              GEO identity of the condition files (§6.5)
  yd201_glu_identity.py            Vaishnav "Glu" vs ours (§6.3)
  yd202_build_corpus.sbatch        the corpus build that produced outputs/yeast_corpus
  yd203_yeast_smoke.sbatch         the end-to-end SINGLE-condition yeast run (§3.3)
  yd203_check.py                   its artefact check -- ravels, so single-condition only
  yd207_two_condition.sbatch       the end-to-end TWO-condition verification (§3.4)
  yd207_check.py                   reads the condition count out of labels.npz, recomputes the
                                   contrast from the arrays, and checks the meta against it
  yd231_guards.{py,sbatch}         fires every label-source refusal (and fails if one is
                                   ACCEPTED), on CPU; also reads the real per-column
                                   variances off the corpora -- the §3.2(g) table
  yd232_std_ab.sbatch              the loss A/B: one architecture, one corpus, three seeds,
                                   one bit changed. Submit twice, `auto` and `off`
  yd232_report.py                  reads that A/B back out of the artefacts, recomputing the
                                   contrast from the prediction arrays (§3.5)
  ev210_evoloop_package_check.sbatch   the evoloop scaffold from a clean checkout, on CPU (§4.5)
  ev210_cost_summary.py            what our agent-backed evoloop searches really cost (§4.5)
scratchpad/dec23/ar195_{verify,axes,diversity,truncation}.py   the analysis tools of §1
scratchpad/nov25/ac61_start300k.sbatch     the "from the full base" reference arm (§5.1)
scratchpad/nov25/{build_mix_pool,retrain_top8}.py, make_stage{B,C}_manifest.py,
  stage{B,C}_manifest*.tsv         Track B's stage runners (§5)
scratchpad/nov25/{vz157_characterize,vd158_learn_difference}.py   the condition-pair analysis (§2.2)
scratchpad/nov25/yp165_{prep,train,report,sd}.py, yl147_pair_matched.sbatch, yl151_mse.sbatch
scratchpad/nov25/yeast_ladder.py           size ladder on the condition pair, pair held out together
scratchpad/nov24/build_yeast_pools.sbatch  how the 5 yeast pools were built, and why only 5
```

---

## 11. Done, overall

The handoff has succeeded when, without asking us anything:

1. ~~A yeast student can be trained from the repo, on a yeast pool, and its artefacts pass an
   artefact-level check.~~ **Done** — §3.3. Two of them: one from
   `scripts/yeast/bench33_yeast.py` and one from a `--task yeast` architecture-search cell,
   both scored on the DREAM panel and both passing `scratchpad/dec24/yd203_check.py`.
2. ~~`albench doctor` says something true about yeast assets.~~ **Done** — 9 yeast assets, each
   with a real `how_to_get`.
3. ~~The architecture loop can take a yeast corpus, and refuses rather than running the human
   path on it.~~ **Done** — `--task yeast`, with all three refusals exercised and a scored
   model out the other end.
4. ~~The split is fixed, documented and checked for leakage.~~ **Done** — §2.4: random split
   under seed 42, 0 exact and 0 one-substitution overlaps at 600k and 1M, for the
   single-condition corpus, the two-condition corpus, and the cross-source case the
   construction does not cover. The audit exits non-zero, so it can sit in a build step.
4b. ~~The default is the setting the experiments run in, and the contrast objective is
   selectable.~~ **Done** — §3.4. The default corpus is glucose/glycerol, a two-condition
   validation set exists (`yeast_pair_val_cache`), the two condition counts refuse each other
   by name in both directions, and `r2_diff x var(diff)` is computed and stamped by both
   harnesses and the loop.
4c. ~~The search trains on labels that exist for the objective, and the loss does not favour
   one condition.~~ **Done** — the search trains on the measured de Boer pair by default
   (start-here block, §4.1 step 0), which is what makes a two-condition search possible at
   all while the oracle predicts one condition; the two label sources cannot be mixed without
   saying so; and the loss is standardised per condition, with §3.5 measuring what that did.
   **What is NOT done**: the search still *selects* on the mean per-condition r (§3.2h). That
   is the one decision left to take before the first real wave, and §3.5 says the loss change
   is not a substitute for it.
5. A corpus-axis result exists for yeast, reported against a replicate floor, above a stated
   quality floor, with `cap_hit` false for the models in it. **Open.** Needs the yeast noise
   floor (§3.2d) and the re-measured time budget (§3.2b) first.
6. A reservoir × acquisition arm from the full yeast base has run **with its matched
   from-scratch control**, at 3 pools, with the yeast noise floors measured. **Open**, and
   gated on a yeast acquisition bank (§5.4) rather than on missing code.
7. Anything in [§3.2](#32-what-is-still-missing--state-this-plainly-do-not-design-around-it-silently)
   that gets built is written back into this file, so the next person does not rediscover the
   same gap.
