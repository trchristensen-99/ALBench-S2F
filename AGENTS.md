# Working in this repo (for LLM coding agents and new contributors)

Read this before changing anything. It is short on purpose.

## What this project is

We are choosing what sequences to put on a ~3.2M-oligo MPRA library. A **reservoir
strategy** decides how candidate sequences are generated; an **acquisition
strategy** decides which of them to select. We train small student models on
oracle-labelled sequences from each strategy and compare how well they generalise,
so the deliverable is a *training corpus recommendation*, not a model.

## The 60-second orientation

```bash
uv sync                       # environment
albench doctor                # which data assets you have, and how to get the rest
albench list                  # every strategy and every tunable parameter
albench list --kind acquisition   # just the acquisition methods
albench generate --strategy random --n 1000 --out /tmp/x.npz   # needs no data at all
```

`albench doctor` is the first thing to run and the first thing to check when
something fails. Missing data is by far the most common cause of a crash, and the
error tells you how to obtain each file.

## Where things live

| path | what it is | should you edit it? |
|---|---|---|
| `albench/registry.py` | the strategy table: name → factory, adapter, parameters | yes, to add a strategy |
| `albench/reservoir/` | the samplers themselves | yes |
| `albench/acquisition/` | acquisition methods | yes |
| `albench/paths.py` | where every external data asset lives | only to declare a new asset |
| `albench/cli.py` | the `albench` command | rarely |
| `experiments/`, `scripts/` | research code, accreted over a year | treat as legacy; do not copy its patterns |
| [docs/YEAST_HANDOFF.md](docs/YEAST_HANDOFF.md) | the yeast half: what exists, what does not, and what the human wave already settled | yes, when a gap it lists gets filled |

**Working on yeast? Read [docs/YEAST_HANDOFF.md](docs/YEAST_HANDOFF.md) first.** Yeast now has its
own package (`albench/yeast/`: input standard, encoder, loaders, student harness), its own assets in
`albench/core/paths.py`, and its own data path in the architecture loop behind `--task yeast`, which
refuses the human input standard and a human-stamped pool by name. **Pass `--task yeast`.** The
default is `k562`, and a yeast pool on the human path loads human test sets and reports plausible
nonsense — which is what it did until Dec 24. **The yeast default corpus is the two-condition
glucose/glycerol pair** (`outputs/yeast_corpus/pair_GluGly_d*.npz`, stamped `deboer_measured`),
because the library is bought for the *difference* between the conditions: the endpoint is
`r2_diff × var(diff)` (`albench/core/contrast.py`), absolute recovered variance and never a ratio.
The pool decides the condition count — `--n_out` and the validation set are taken from it, and a
corpus and validation set that disagree are refused by name in both directions. The
single-condition DREAM corpora (`random_d*.npz`, `dream_measured`) remain supported for
pretraining and for comparison with the published challenge; they are not the default, and until
Dec 24 they were, which meant the documented search could not select on the contrast objective at
all. `albench/yeast/standard.py` is a standard, not a
hyperparameter: the same rule as `harness_standard.py`. The handoff's §3.2 lists the gaps that are
still open; keep it true.

`experiments/` and `scripts/` contain a lot of one-off analysis. It is kept for
reproducibility. **It is not the API and not a style model.** New shared code goes
in `albench/`.

## Acquisition methods: one table, and why the controls are not optional

**`albench/core/registry.py` is the only acquisition table.** `albench.acquisition.run_al.METHODS`
is derived from it (`registry.acq_names()`), so a method registered there is runnable from the AL
loop, sweepable, printed by `albench list`, and parseable by the readouts — with one edit. There
used to be two tables that shared six names; six registered methods were unreachable from the loop,
six methods the study runs were absent from the registry, and one class had a different spelling in
each. That produced a real bug downstream: a readout regex built from a hand-kept copy of the list
filed `coverage_random` as rule `random`, inside the control it is compared against. A rule with two
historical spellings is ONE Spec plus an entry in `ACQ_ALIASES`, never a second Spec.

BADGE and BatchBALD both have failure modes that return a full, plausible batch while
actually selecting at random, with nothing in the output to say so:

- **BADGE**: the last-layer gradient under the model's own prediction as a
  pseudo-label is exactly zero for every candidate, so k-means++ runs on identical
  zero vectors. We use the expected gradient outer product instead, weighted by
  epistemic/aleatoric. `badge_epistemic_only` and `badge_kmeanspp_only` exist so a
  gain can be attributed to the fusion rather than to either half.
- **BatchBALD**: an M-member posterior has rank <= M-1, so a 384-batch from 10
  members is ~375 arbitrary picks. The implementation warns and records
  `n_informative_`.

If you add an acquisition method, add its controls at the same time.

## Adding a reservoir strategy

1. Write the sampler in `albench/reservoir/`, subclassing `ReservoirSampler`.
   Its `generate()` may take whatever arguments it needs.
2. Add one `register(Spec(...))` call in `albench/registry.py`. The `adapter`
   field is where you say how to call your `generate()` from a `Context`.
3. Declare every knob in `params` with a default and a one-line help string.
   If it is not in `params`, nobody can sweep it, and that is the whole point.
4. Declare any data files in `albench/paths.py` with a real `how_to_get`.

Nothing else needs to change. No if/elif to extend, no new YAML file per parameter
value — that was the old design and it is what made the codebase hard to extend.

## Training students: the menu of configurations

The student is not one network but an ensemble of up to 33 model-written configurations (architecture source + training recipe), trained on
whatever labelled set you have and stacked on the validation set. `albench.ensemble.menu` is the library for it (`Menu`, `train_member`,
`MenuEnsemble`, a `SequenceModel` for the AL loop), `albench menu list|export|train|stack|predict` the command line, and
[docs/MENU.md](docs/MENU.md) says how many configurations to train per dataset size (K = 21 / 11 / 12 at 10k / 30k / 100k) and why. The published MPRA-LegNet, trained with the per-size recipe measured on Nov 1 (see [docs/TUNED_LEGNET.md](docs/TUNED_LEGNET.md)), beats the menu at 30k and 100k and is the reference every other student should be
compared with; the menu is still the better student only at 10k, and a combined set is best there. Do not copy
`scripts/program_oct22/menu_retrain.py`: it is the experiment script, kept so old runs can be reproduced. Two guards that are not obvious: the
validation set is the oracle_v3-labelled `val_v0c` asset (never train on it), and the library refuses to train with AdamW when a configuration
asks for Muon and the package is missing (the loop would otherwise fall back silently).

## The student input standard (fixed; do not change it in passing)

Every student sees the 200-bp insert inside its real plasmid context: **20 real flank bases on each side (input 240 bp)**, with the training window shifted by up to +-10 bases over the real plasmid sequence and the
centred window at evaluation; predictions average the two strands. This is how the oracle that labels every sequence reads it, and it was worth about +0.07 test r over the bare insert (Evidence Ledger, slides on
context). The constants live in `albench/arch_search/harness_standard.py`; the library (`albench.ensemble.menu`), the retraining script and the AutoResearch loop take them from there, and a proposal cannot change
them. A run that deliberately differs says so with an explicit flag (`--flank_ctx`, `--shift_max`, `--no_context`) and is not comparable with the study's numbers. Do not hard-code 200 in new code: use
`INPUT_LEN`, and use `flank_context.wide_onehot` / `flank_context.wrap` rather than your own padding. The value stays at 20 until the context and shift sweeps (`sw38_` cells) show something better; if they do, edit
`harness_standard.py` and nothing else.

**There are two shifts and only one of them is yours to set.** `flank_context.WideCrop` slides a wider window over *real* plasmid bases; the training loop's own `shift()` slides the already-cropped tensor and fills
what it vacates with *zeros*. The second is correct only on the bare insert. `harness_standard.harness_shift_max(task=..., wide=...)` is the one place that decides it (0 with flank context, 0 for yeast — see
`albench/yeast/standard.py` — and 10 on the bare insert), and `train_one` **raises** rather than defaulting when nobody has said. It used to default to 10, which two arms that bypass `main()` inherited without anyone
choosing it: every evoloop design and every yeast architecture-search model got both shifts at once, and the value was missing from the stamp, so the metas read as the control arm's. Any new caller of `train_one`
passes `shift_max=` or sets `AL_SHIFT_MAX`, and stamps it.

**AlphaGenome-based students are baselines, never members.** AlphaGenome-FT students (frozen or fine-tuned) are reported as a baseline and a ceiling, individually and as an ensemble. They are not
members of the per-D ensembles and are not used in scaling or reservoir comparisons: the encoder carries a lot of outside knowledge and is architecturally close to the oracle ensemble that labels the data.
Students that learn only from the training set (the menu, the published MPRA-LegNet with many independent seeds, AutoResearch runs) are the ones that measure what a corpus adds.

## House rules that are not obvious

- **No absolute paths in `albench/`.** Everything resolves through
  `albench.paths.resolve()`. The one exception is the `fallbacks` tuple, which is
  explicitly for "this happens to exist on the CSHL cluster".
- **Verify with a measurement, not with "it runs".** Several bugs here were silent:
  a sampler that returned 34% duplicate sequences, a parameter that was declared and
  never read, a transition/transversion knob that produced half the ratio it was set
  to. All of them ran fine and produced plausible output. When you change a sampler,
  measure the property you changed.
- **Pools are nested.** Use `outputs/grid_pools/k562_nested/{strategy}_d{D}.npz` (canonical, seed 42) or
  `outputs/grid_pools/k562_reps/{strategy}_r{1,2,3}_d{D}.npz` (independent labelled draws, one per independent run; build with
  `scripts/slice_replicate_pools.py`). Every size inside a pool is a prefix of the next, so a size comparison varies only the
  amount of data. `k562_cumulative/` is legacy: its sizes are separate draws (and for genomic the sizes differ in label
  distribution), so it only reproduces old results; set `HP_REQUIRE_NESTED=1` to make the loader refuse it.
- **Chromosome holdouts are real, and absolute.** chr7/chr13 are test, chr19/21/X are
  validation. The five names live in `albench/core/holdouts.py`; import them, do not
  re-type them — every time they were re-typed one copy came out short, which is how
  `zoonomia` drew 7.37% of its regions from validation chromosomes while
  `zoonomia_orthologs` did not. **Validation is never carved at random out of the
  training pool.** `load_chr_train_pool` refuses that (it put 874 of 1,000 D=10k
  validation rows into the D=30k training set, as well as selecting on training
  chromosomes); `--unsafe_random_val_carve` exists only to reproduce a pre-2026-12-22
  number and stamps `val_protocol=per_combo_10pct` so such a run can never be mixed with
  the others. Check the holdout with a measurement — `assert_no_heldout_chroms` on the
  chromosome column, and the train/val sequence-overlap guard the loader already runs —
  not by reading the sampler's default.
- **A run says why it stopped.** `albench/core/run_status.py` defines the one vocabulary:
  `stop_reason` ∈ {`completed`, `early_stop`, `time_cap`, `asked_to_stop`, `paused`,
  `unknown`}, written by whoever ran the epoch loop, plus the tri-state
  `cap_hit`/`truncated_by_time`/`converged` derived from it. **`unknown` is a value, not
  an absence**, and `None` is not `False`: the hand-rolled `cap_hit` it replaces reported
  `False` for a run whose epoch count was unknown, so a run guillotined at the full 7200s
  of a 7200s cap was filed as "stopped by patience" all the way into the Evidence Ledger.
  Writers call `stop_fields(...)`; readers call `classify(...)` and count the unknowns.
  The per-model wall budget comes from `albench/core/time_budget.py` and scales with `D`
  — a flat cap sized at 10k truncated 6 of 8 architectures at the top sizes. Long jobs
  pass `--requeue` for stop-and-reload (checkpoint per epoch, `SIGUSR1` → pause →
  `scontrol requeue`), so a `slow_nice` preemption resumes rather than losing the model.
- **Reservoirs are generated at 1M+ scale.** A per-sequence Python loop that is fine
  at n=1,000 will not finish at n=1,000,000. Vectorise.
- **Parameters get stamped into output artefacts.** Do not remove that; we have been
  burnt by caches whose provenance was unknowable.

## Testing

```bash
pytest tests/ -q                    # unit tests
python scripts/test_samplers_fast.py   # sampler behaviour against real data (needs assets)
ruff format . && ruff check .       # pre-commit runs both
```

## Conventions

- Python ≥3.11, `from __future__ import annotations`, type hints on public functions.
- Docstrings say *why*, not *what* — the code already says what.
- stdlib imports, blank line, third-party (ruff enforces `I001`).
