# Yeast handoff — architecture search and reservoir × acquisition

**Self-contained.** Written for a collaborator (de Boer lab) and for agents working on their
behalf, with **no access to the originating conversation or to the author's notes**. Everything
needed to understand what we learned, what to run, what to verify, and what is *not* built yet is
below.

Snapshot: **2026-12-24**. Job IDs and queue states go stale within hours — every piece of live
state in this document is a command you re-run, never a number you read off the page.

Repo: `https://github.com/trchristensen-99/ALBench-S2F`
Cluster copy (CSHL): `/grid/wsbs/home_norepl/christen/ALBench-S2F`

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
| proposer model | `LLM_MODEL` defaulted to a cheaper model for **139 cells** |
| `n_out` vs. validation column count | training got 2 columns while validation got 1, for a week |
| RC mode | `AL_RC_MODE` was never set; cost **0.032 genomic r** |
| the input standard | a launcher comment said "taken from harness_standard" and was worth nothing |
| `AR_PER` / `AR_ROUNDS` | applied, then clobbered by a `case` fallback on the array index |
| the time cap | see [§1.5](#15-time-caps-must-scale-with-d-and-with-the-gpu) |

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

**Decision: glucose/glycerol.** 5.8x the recoverable contrast of complex/defined.

Two traps in the complex/defined option, both verified before any model was trained:

- The published complex/defined test files are **normalised differently** (sd ratio 0.66), so about
  **80% of their difference variance is a level artefact**, not biology.
- Their two training files are labelled `Glu` (complex media) and our de Boer carbon-source file is
  also labelled `Glu`. **Different experiments on a different axis** — they must not be pooled on
  the strength of a shared label.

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

### 2.3 Cost

Yeast runtime is **~10x mammalian** at comparable settings, and the yeast base sizes are 600k and
6M rather than 30k–300k. Experiment *selection* therefore matters more than it does in human:
the cheapest way to save a yeast GPU-month is not to run the arm. [§1.1](#11-loop-shape-does-not-matter-corpus-does)
is the single biggest saving available.

---

## 3. What the repo actually has for yeast — and what it does not

**Read this section before promising anyone a result.** Several things that read as "supported"
are not.

### 3.1 What exists and works

| thing | where | state |
|---|---|---|
| yeast dataset loader, real plasmid context, 6-channel encoding | `data/yeast.py` | works; flank literals **verified against the raw DREAM file** (100% of 400,000 sampled rows) |
| yeast DREAM-RNN oracle (10 folds) | `outputs/yeast_prod/fold_*_e12_prod/` (cluster) | works, r 0.9647 — see [§2.1](#21-the-oracle-is-dream-rnn-with-two-known-gaps-now-fixed) |
| oracle loader dispatch | `experiments/exp1_1_scaling.py::_load_oracle(task="yeast", oracle_type="dream_rnn")` | works |
| oracle training / folds / eval classes | `experiments/train_dream_rnn_oracle.py`, `scripts/build_yeast_folds.py`, `scripts/build_yeast_eval_classes.py`, `scripts/pipelines/yeast_oracle.sh` | works |
| RC-augmentation regression test | `tests/test_yeast_rc_aug.py` | works |
| yeast pool generation + labelling | `scripts/build_pool.py --task yeast --oracle dream_rnn` | works, **for 5 strategies only** (below) |
| built yeast pools | `outputs/grid_pools/yeast_raw/*.npz` (cluster) | 5 strategies × 30k, generation seed 42 |
| condition-pair analysis | `scratchpad/nov25/{vz157_characterize,vd158_learn_difference,yp165_prep,yp165_train,yp165_report}.py` | works; produced [§2.2](#22-the-condition-pair-glucoseglycerol-not-complexdefined) |
| size ladder on the condition pair | `scratchpad/nov25/yeast_ladder.py` | works; holds the **pair** out together, so the difference is not leaked |
| yeast eval panel by DREAM test classes | `scratchpad/nov25/ye150_yeast_eval_panel.py`, `scripts/analysis/eval_yeast_oracle_by_class.py` | works |

### 3.2 What is missing — state this plainly, do not design around it silently

**(a) `albench/paths.py` declares no yeast asset at all.**
`albench/core/paths.py` (the real module; `albench/paths.py` is a shim that aliases it) declares 11
assets — `hg38`, `jaspar_meme`, `cisbp_meme`, `zoonomia_rates`, `encode_peaks`, `bg_cache`,
`tf_sets`, `oracle`, `k562_test_sets`, `ag_weights`, `zoonomia_alignment`, `val_v0c`,
`menu_ensembles` — and **not one of them is yeast**. Every yeast path in the repo is an argparse
default (`data/yeast/train.txt`, `data/yeast/eval_classes_v2.npz`, …) or a literal inside a
scratchpad sbatch (`/grid/koo/home/christen/…`). Consequence: **`albench doctor` is silent about
yeast**, and a missing yeast file fails as a bare `FileNotFoundError` with no `how_to_get`.

*Fix, if you want it fixed:* add `Asset(...)` entries for `yeast_train`, `yeast_test`,
`yeast_oracle`, `yeast_pair_glugly` in `albench/core/paths.py` with real `how_to_get` strings, and
resolve through `albench.paths.resolve()`. That is a ~30-line change and it is the single most
useful piece of plumbing a new contributor could add.

**(b) There is no yeast student harness.**
`scripts/program_oct22/bench33_legnet.py` — the harness that trains every student in the human
study — is K562-only: 200-bp insert, the 240-bp input standard, real *human* plasmid flanks, the
V0c validation asset, and 18 K562 evaluation sets. This was already written down in
`scratchpad/nov24/build_yeast_pools.sbatch` ("a yeast student needs its own … that is the thing
standing between us and a yeast recommendation") and **it is still true today**. A yeast student
harness is the first thing to build, and both tracks are blocked on it.

**(c) The architecture-search entry point cannot take a yeast pool unmodified.**
`albench/arch_search/arch_autoresearch.py` takes `--reservoir_cache <npz>`, which *looks* general.
It is not:

- `load_chr_train_pool()` (in `experiments/scaling_hp_search.py`) **refuses any pool not stamped
  with the canonical human oracle id**. A DREAM-RNN-labelled pool needs `HP_ALLOW_UNSTAMPED=1`,
  which also switches off the guard that catches a genuinely wrong label space.
- Validation defaults to **human chr19/21/X**. A yeast run must pass `--val_cache`; the val-cache
  loader has the same oracle-stamp guard and the same override.
- `load_chr_test_genomic()` and `load_all_test_sets()` are called **unconditionally** (around
  lines 1235–1236). They are human K562 assets. A yeast run would one-hot human 200-mers at the
  yeast length and write **meaningless numbers into `labels.npz` and every test metric**, without
  crashing and without warning. The loop would still *select* correctly (selection is on
  validation), but every reported test/eval number would be nonsense.
- `args.seq_len = 200 + 2 * ctx_F` is hard-coded whenever flank context is on, and
  `flank_context.wide_onehot()` concatenates the **human** plasmid flanks from
  `albench/arch_search/plasmid_flank.py`. Pointing it at yeast sequences attaches human plasmid.
- `wide_onehot()` / `one_hot()` are **4-channel**. The yeast setting is 6 channels (ACGT + RC flag
  + singleton flag) per `data/yeast.py` and `albench/task.py`, and the yeast construct is an 80-bp
  variable region inside a 150-bp padded promoter whose real plasmid context **runs out** — so the
  human "20 real bases each side" standard does not transfer and padding is unavoidable
  (`data/yeast.build_yeast_context`, which says this explicitly).

*Verdict:* **a yeast architecture search needs a yeast data/eval path in the loop**, not just a
different `--reservoir_cache`. See [§4](#4-track-a--yeast-architecture-search) for the smallest
version of that change.

**(d) Only 5 of the reservoir strategies run under `--task yeast`.**
Working: `random`, `random_gc_sweep`, `motif_shared_core`, `motif_ct_enriched`,
`motif_syntax_core` — the ones that *generate*. The ones that *derive* (`partial_mutagenesis`,
`evoaug_structural`, `gc_matched`, `dinuc_shuffle`) are **refused outright** by `build_pool.py`,
because the only candidate pool wired up is the human genomic background and running them would
silently perturb human sequence and drop an 80-bp fragment of a human CRE into the yeast promoter
context. The refusal is correct; the missing piece is a **yeast `genomic` reservoir (native
S. cerevisiae promoters)**, which does not exist and is the arm a yeast comparison most needs.

**(e) The existing yeast pools are 30k, not 600k/6M.**
`outputs/grid_pools/yeast_raw/` holds 5 pools at 30,000 sequences each. The yeast plan is organised
around base sizes of **600k and 6M**. Those pools are a smoke test, not a base.

**(f) Half of Track B's machinery is not in git.**
`albench.acquisition.run_al` (the acquisition entry point) is in the repo. The stage runners'
helpers — `build_mix_pool.py`, `retrain_top8.py`, `stageB_manifest*.tsv`, the `big10M_rep*.npz`
pools — live only in `/grid/koo/home/christen/nov25_extra/bin/` and `/…/pools/` on the CSHL
cluster. **They cannot be obtained from GitHub.** Either ask for them to be committed, or write
yeast equivalents (they are short).

---

## 4. Track A — yeast architecture search

### 4.1 Order of work

1. **Build the yeast student harness** ([§3.2b](#32-what-is-missing--state-this-plainly-do-not-design-around-it-silently)).
   Smallest honest version: a `bench33_yeast.py` sibling that (i) encodes with
   `data/yeast.build_yeast_context` at 6 channels, (ii) validates on a held-out fold of the DREAM
   train file, (iii) evaluates on the **71,103-sequence DREAM 2022 test set** broken out by its own
   classes (`scripts/build_yeast_eval_classes.py` already produces that breakdown), and (iv) writes
   the same `meta.json` keys the human harness writes, so `ar195_verify.py` and `ar195_axes.py`
   work on it unchanged. Point (iv) is worth the extra hour — all the analysis tooling in
   [§1](#1-read-this-before-designing-anything) is keyed on those artefacts.
2. **Put the yeast constants in one place**, the way `albench/arch_search/harness_standard.py` does
   for human (`FLANK_CTX=20`, `SHIFT_MAX=10`, `INSERT_LEN=200`, `INPUT_LEN=240`). Do **not**
   hard-code 150 or 80 in new code; make a `harness_standard_yeast.py` and import from it. The
   human file's rule applies: a proposal cannot change the standard, and a run that deliberately
   differs says so with an explicit flag and is not comparable.
3. **Give the loop a yeast data path.** Either add a `--task yeast` branch that swaps the three
   human loaders (`load_chr_train_pool`, `load_chr_test_genomic`, `load_all_test_sets`), or — the
   cheaper route — add a `--test_sets <npz>` / `--no_test_sets` option so the loop can run with
   validation-only selection and no human assets loaded at all. Either way, **make the human path
   fail loudly rather than plausibly** when a yeast pool is passed; the current failure mode is
   silent nonsense.
4. **Re-measure the time budget** ([§1.5](#15-time-caps-must-scale-with-d-and-with-the-gpu)) before
   the first real wave, with `scripts/analysis/cap_audit.py` on yeast metas.
5. **Then search.** Vary corpus, then size. No loop-shape arms.

### 4.2 Running the loop (once the yeast path exists)

```bash
.venv/bin/python -m albench.arch_search.arch_autoresearch \
  --reservoir_cache <yeast pool .npz> \
  --D 600000 --out_dir <out> \
  --rounds 12 --per_round 4 \
  --n_out 2                      # two conditions: glucose, glycerol \
  --val_cache <yeast val .npz>   # MANDATORY for yeast; default val is human chr19/21/X \
  --max_params 4000000           # lighter students are the priority (§1.4) \
  --elites 0                     # loop shape is a spent axis (§1.1) \
  --requeue --resume             # survive slow_nice preemption
```

`--n_out 2` makes the loop score the **r of the difference** as well as each column, and tells the
proposer so. The pool decides how many label columns there are; `--n_out` only has to agree, and a
mismatch is caught up front rather than as a shape error 20 GPU-minutes into training. The
validation set is checked for the same column count — that check exists because a 2-column run once
validated against a 1-column cache and every model died mid-training on a broadcast error.

Useful environment switches (all read back by `ar195_verify.py`): `AL_RC_MODE`, `AL_PRECISION`,
`AL_ONECYCLE_FULL`, `AL_PATIENCE`, `AL_EMA`, `LLM_MODEL`.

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

### 4.4 Done, for Track A

- A yeast student harness exists, its constants live in one file, and `ar195_verify.py` passes on
  a cell produced by it.
- The time budget has been re-measured on yeast metas, and `cap_hit` is false for ≥90% of models in
  a wave.
- A corpus axis has been run with replicate cells as the denominator, and the result is reported as
  Δ against the **replicate** floor, not against within-cell pairs.
- An accuracy-per-parameter table exists, and the recommended student is the lightest model within
  noise of the best, not the best.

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

Step 2 is the **human** harness ([§3.2b](#32-what-is-missing--state-this-plainly-do-not-design-around-it-silently)); yeast needs its own.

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

### 5.4 Yeast-specific blockers for Track B

1. **No yeast student** ([§3.2b](#32-what-is-missing--state-this-plainly-do-not-design-around-it-silently)) — blocks step 2.
2. **No yeast base pool at 600k/6M** ([§3.2e](#32-what-is-missing--state-this-plainly-do-not-design-around-it-silently)). The raw material exists
   (6.6M sequences measured in both conditions, [§6](#6-data-where-it-is-and-where-it-came-from)); what does not exist is a
   labelled, nested, stamped pool in the repo's pool format.
3. **No yeast `genomic` reservoir** ([§3.2d](#32-what-is-missing--state-this-plainly-do-not-design-around-it-silently)) — and 4 of 9 reservoir
   strategies are unavailable for yeast at all.
4. **Pools must be nested.** Every size inside a pool must be a prefix of the next, so a size
   comparison varies only the amount of data. Human canonical pools are
   `outputs/grid_pools/k562_nested/{strategy}_d{D}.npz`; `k562_cumulative/` is legacy (its sizes are
   independent draws) and `HP_REQUIRE_NESTED=1` makes the loader refuse it. **Build the yeast pools
   nested from the start** — we did not, in human, and it cost a re-run.

---

## 6. Data: where it is, and where it came from

### 6.1 Yeast MPRA (the DREAM challenge data)

De Boer et al., *Nature Biotechnology* (2024) — the Random Promoter DREAM Challenge release.
**Zenodo: https://zenodo.org/records/10633252**. 6,739,258 random 80-bp promoters padded to 150 bp,
mean expression by YFP cell sorting, plus a 71,103-sequence test set covering random, native,
designed-high, designed-low, SNV-pair, motif-perturbation and motif-tiling classes.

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

### 6.2 The condition-pair files (de Boer carbon sources)

`/grid/koo/home/christen/nov25_extra/yeast_deboer/` — built by us, **not in git**:

```
Glu.txt.gz / Gly.txt.gz / Gal.txt.gz       raw per-condition
Glu.seq / Gly.seq / Gal.seq, *.sorted      intermediates
pair_GluGly.tsv     127 MB   1,013,124 rows   <- THE PAIR WE CHOSE
pair_GalGly.tsv     397 MB
pair_GalGly_full.tsv 876 MB  3,000,000 rows
pair_GluGal.tsv     142 MB
```

Format: `sequence<TAB>exprA<TAB>exprB`, one row per sequence measured in both conditions.

### 6.3 Vaishnav 2022 complex/defined (evaluated and set aside)

`/grid/koo/home/christen/vaishnav2022/` — downloaded 2026-12-16, with the authors' `README.md` and
a `download.log` listing the files fetched: `complex_media_training_data_Glu.txt` (3.6 GB),
`defined_media_training_data_SC_Ura.txt` (2.5 GB),
`S288C_reference_promoter_expression_in_both_media.tsv` (the only genuinely **paired** file, native
S288C promoters in both media), `Native_{complex,defined}.csv`,
`Random_testdata_{complex_media.txt,defined_media.csv}`.

Kept for reproducibility of the decision in [§2.2](#22-the-condition-pair-glucoseglycerol-not-complexdefined); **not** the pair the study uses.

### 6.4 Built yeast pools

`/grid/wsbs/home_norepl/christen/ALBench-S2F/outputs/grid_pools/yeast_raw/` — 5 files, 30k each,
generation seed 42, labelled by the DREAM-RNN ensemble:
`{random, random_gc_sweep, motif_shared_core, motif_ct_enriched, motif_syntax_core}__g42__*.npz`.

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

# which data assets exist, and how to get the ones that do not (silent about yeast — §3.2a)
albench doctor

# every strategy and every tunable parameter
albench list
albench list --kind acquisition

# does anything run at all? (needs no data)
albench generate --strategy random --n 1000 --out /tmp/x.npz

# tests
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

---

## 9. How to work here without colliding with us

**Recommendation: fork on GitHub, branch per piece of work, and keep yeast-specific code in yeast
paths.** Concretely:

1. **Fork `trchristensen-99/ALBench-S2F`** rather than taking a branch on it. Our `main` moves
   daily (the dispatcher auto-commits), several long-lived branches are in flight, and a
   `git reset --hard` on a shared clone has already deleted untracked data once. A fork gives you a
   stable base and costs nothing; you open PRs when you want something upstream.
2. **Branch per piece of work**, named for what it does, not for who you are:
   `yeast-student-harness`, `yeast-genomic-reservoir`, `yeast-paths-assets`.
3. **Keep new code in yeast-specific paths** so merges are trivial:
   - shared, reusable library code → `albench/yeast/` (new package) — this is the only place
     long-lived code belongs
   - runnable pipelines → `scripts/yeast/`
   - experiment-specific, one-off, throwaway → `scratchpad/<your-tag>/` (we use a date dir,
     `scratchpad/dec23/`; anything works as long as it is yours)
   - documentation → `docs/YEAST_*.md`
4. **The four files where a conflict is likely**, so touch them deliberately and in their own small
   PR: `albench/core/paths.py` (asset declarations), `albench/core/registry.py` (the strategy
   table), `albench/core/time_budget.py` (the measured constants), and
   `albench/arch_search/arch_autoresearch.py` (the loop). Everything else is unlikely to collide.
5. **Do not change `albench/arch_search/harness_standard.py`.** It is a standard, not a
   hyperparameter — the human study's numbers are only comparable because it is fixed. Yeast gets
   its own constants file.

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

albench/core/paths.py              asset table (NO yeast assets — §3.2a); albench/paths.py is a shim
albench/core/registry.py           strategy table: name -> factory, adapter, parameters
albench/core/time_budget.py        per-model wall cap, scaled with D and GPU (§1.5)
albench/core/holdouts.py           chromosome holdouts
albench/task.py                    TaskConfig; knows yeast is 6-channel, 18-bin KL
albench/reservoir/                 samplers (5 of 9 work for yeast — §3.2d)
albench/acquisition/               acquisition rules + run_al.py (the entry point)
albench/arch_search/
  arch_autoresearch.py             the architecture loop (human-only data path — §3.2c)
  agent_loop.py                    multi-agent proposer/coder/reflector variant (--loop agent)
  harness_standard.py              the human input standard; DO NOT EDIT for yeast
  flank_context.py, plasmid_flank.py   HUMAN plasmid flanks, 4-channel
  val_cache.py                     alternative validation set loader + its guards
  dream_rnn_ref.py, dream_attn_ref.py  DREAM architectures as reference code for the proposer

data/yeast.py                      yeast loader, verified flanks, build_yeast_context
experiments/exp1_1_scaling.py      _load_oracle / _load_yeast_dream_oracle (§2.1)
experiments/train_dream_rnn_oracle.py   yeast oracle training
experiments/scaling_hp_search.py   the human data loaders the arch loop imports
scripts/build_pool.py              generate + label one pool (--task yeast --oracle dream_rnn)
scripts/build_yeast_folds.py, build_yeast_eval_classes.py, predict_yeast_eval_classes.py
scripts/pipelines/yeast_oracle.sh  prepare / train / predict / compare / status
scripts/program_oct22/bench33_legnet.py   the HUMAN student harness (§3.2b)
scripts/analysis/cap_audit.py      re-measure the time-budget constants
scripts/analysis/eval_yeast_oracle_by_class.py

scratchpad/dec23/ar195_{verify,axes,diversity,truncation}.py   the analysis tools of §1
scratchpad/nov25/ac61_start300k.sbatch     the "from the full base" reference arm (§5.1)
scratchpad/nov25/pm125_{pools,stageB}.sbatch, make_stageB_manifest.py   the reservoir x acquisition grid
scratchpad/nov25/{vz157_characterize,vd158_learn_difference}.py   the condition-pair analysis (§2.2)
scratchpad/nov25/yp165_{prep,train,report,sd}.py, yl147_pair_matched.sbatch, yl151_mse.sbatch
scratchpad/nov25/yeast_ladder.py           size ladder on the condition pair, pair held out together
scratchpad/nov24/build_yeast_pools.sbatch  how the 5 yeast pools were built, and why only 5
```

---

## 11. Done, overall

The handoff has succeeded when, without asking us anything:

1. A yeast student can be trained from the repo, on a yeast pool, and `ar195_verify.py` passes on
   its artefacts.
2. `albench doctor` says something true about yeast assets.
3. A corpus-axis result exists for yeast, reported against a replicate floor, above a stated
   quality floor, with `cap_hit` false for the models in it.
4. A reservoir × acquisition arm from the full yeast base has run **with its matched
   from-scratch control**, at 3 pools, with the yeast noise floors measured.
5. Anything in [§3.2](#32-what-is-missing--state-this-plainly-do-not-design-around-it-silently) that
   got built is written back into this file, so the next person does not rediscover the same gap.
