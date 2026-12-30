#!/bin/bash
# w310 (AXIS: TRAINING SIZE) -- the yeast architecture search at D=100,000, which has never
# been run, plus a matched D=30,000 control under the SAME code.
#
# WHY THIS AND NOT ANOTHER PROPOSER ARM. The proposer-side axis is measured dead on both
# organisms: the yeast five-arm test (base/prixfixe/placebo/elites/framing) separated no arm
# and left the single best model in the PLACEBO, and the human loop-shape/framing arm moved
# residual correlation by -0.0005. Re-running arms buys another null. SIZE is the axis with a
# measured, significant effect that has never been searched: yeast at D=30k is SATURATED --
# 541 models collapsed to ONE residual-correlation cluster -- while D=100k is worth +0.0162
# val r (2.5 sigma) and is the only thing that moved the contrast endpoint (+0.288, 3.3 sigma).
# The existing D=100k evidence is FOUR FIXED architectures from tb253; nothing has ever
# SEARCHED there.
#
# WHY A D=30k CONTROL IS PART OF THE SAME WAVE, AND NOT BORROWED FROM y230. The 39 existing
# y230/y230v cells ran on the pinned snapshot 66b8608. This wave runs on w300 (cluster working
# tree, sha 4538d7aa + uncommitted stamps) because 66b8608 writes neither `D` nor
# `shift_max_used` into a model meta, and those are the two facts this wave must be able to
# PROVE about itself. Different code between the two sizes would confound the size contrast
# with code drift -- and 4538d7aa's own log contains "Measure, rather than assume, what the two
# column-0 definitions cost", i.e. yeast column-0 handling moved. So the control re-runs
# D=30k HERE, under this code. If the control lands inside the existing D=30k base spread
# (9 cells, cell-best mean 0.8378) the two can be pooled and the size contrast gets the full
# D=30k reference; if it does not, the contrast is still valid WITHIN this wave.
#
# ALL CELLS ARE THE `base` ARM: no --context_file, no --elites, no --style. With the arm axis
# null, the plain configuration is the cleanest size contrast and is also what the 9 existing
# D=30k base cells ran.
#
# ---------------------------------------------------------------------------------------
# THE CAP, AND WHY IT IS NOT THE MODULE'S DEFAULT HERE.
#
# albench/core/time_budget.py recommends 45 min/model on H100 at D=100k, but that constant
# (MINUTES_AT_REFERENCE_D) was measured on HUMAN metas: 240 bp inputs and much larger models.
# Yeast is 150 bp. The yeast-grounded number is the one this study already paid for: y230 ran
# D=30k at 20 min/model on H100 and the median model stopped well inside it. Scaling that by
# the module's own fitted exponent,
#
#     (100,000 / 30,000)^0.87 = 2.850   ->   20 x 2.850 = 57 min   (use 60, rounded up)
#
# Sanity check in the other direction: the module's formula at D=30k on V100 gives 78.9 min
# and y230v independently chose 80 from the tb253 pairs. The two routes agree to 1.4%, so the
# exponent transfers and the base constant is the only thing that needed replacing.
#
# 60 MIN IS ALSO THE EQUAL-CENSORING CAP, WHICH IS THE REAL ARGUMENT. The decisive risk in a
# cross-D comparison is that the bigger rung is simply more truncated, so "D=100k is worse"
# would mean "D=100k ran out of clock". Measured over all 541 y230 H100 D=30k models, 38% hit
# the 20-minute cap (stop_reason time_cap 206/541). Projecting each model's full-schedule need
# (epochs_requested x sec/epoch) forward by the measured 2.76x D-factor:
#
#     cap 20 min -> 60% complete at 30k, 16% at 100k
#     cap 45 min ->                      54% at 100k   (module default: MORE censored than 30k)
#     cap 60 min -> 79% at 30k,          62% at 100k   <-- matches the 62% actually observed at 30k
#     cap 90 min ->                      72% at 100k   (LESS censored: flatters the 100k rung)
#
# So 60 min carries the SAME censoring to the new rung as the old rung already had, and the
# model is calibrated (it predicts 60% non-truncation at 20 min where 62% was observed). The
# module's own recommended_cap_min(100000,'H100') = 45 would have made D=100k the more censored
# arm -- biasing the result against the very hypothesis the wave is testing.
#
# V100 = 4x H100, NOT the module's 5x. GPU_FACTORS' 5.0 is a human D=75k/300k number. tb253 ran
# matched architecture x seed x 150 epochs on BOTH classes at YEAST D=30k/100k: per-epoch
# v100/h100 is 2.36x (c01) to 4.29x (dream_rnn), mean ~3.2x. 4x covers the slowest family
# measured (the recurrent models a proposer does suggest here) so no architecture is MORE
# truncated on V100 than on H100, and it does not over-serve by the 1.6x that 5x would. It also
# brackets recommended_cap_min(100000,'V100') = 225.
#
#     H100  cap  60 min   budget 12.0 h   rounds 5 x 4
#     V100  cap 240 min   budget 24.0 h   rounds 5 x 4
#
# ROUNDS ARE 5x4 ON BOTH CLASSES AND THE BUDGET IS WHAT BINDS -- deliberately, because
# cell-best is a MAX over a cell's models and a cell given more models is flattered on the
# primary endpoint. The budgets are sized to deliver the SAME model count as the D=30k cells
# did, not more: measured mean cost is 0.68 h/model at the 60-min H100 cap, so 15 x 0.68 + 1.5 h
# of proposer latency = 11.7 -> 12.0 h, and the 33 D=30k H100 cells delivered a median of
# exactly 15 models. V100: 1.82 h/model x 12 + 1.5 = 23.3 -> 24.0 h.
#
# WHY V100 CELLS EXIST AT ALL when they cost 4x: lane insurance. H100s are contended (0 free,
# 77 running jobs cluster-wide at launch) while ~33 V100s are idle. If the H100 cells never
# get scheduled, the D=100k result still lands.
#
# ---------------------------------------------------------------------------------------
# THIS SCRIPT IS ENV-DRIVEN AND SUBMITTED ONCE PER LANE. Everything that changes with the lane
# -- GPU class, cap, budget, rounds, D -- arrives in the environment and is ECHOED and
# ASSERTED before a single model trains. It is one script rather than three so the guards
# below cannot drift apart between copies, which is how a `case` fallback once clobbered
# AR_PER/AR_ROUNDS and made a run report the launcher's intent instead of its own.
#SBATCH --job-name=w310
#SBATCH --partition=gpuq
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --exclude=bamgpu23
# --requeue plus --signal=B:USR1@300 and the trap below: slow_nice is preemptible, and Slurm's
# --requeue ALONE restarts the cell from scratch, losing the model in flight. USR1 five minutes
# before the wall lets the trainer checkpoint at the next epoch boundary and requeue itself.
#SBATCH --requeue
#SBATCH --signal=B:USR1@300
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/%x_%A_%a.log
set -uo pipefail

K=/grid/koo/home/christen/nov25_extra
SNAP=$K/w300/repo
PY=/grid/wsbs/home_norepl/christen/ALBench-S2F/.venv/bin/python

# ---- everything the lane sets, required rather than defaulted ---------------------------
# A default here is how a V100 cell silently takes an H100 cap. `:?` makes a missing value a
# loud failure at second zero instead of a plausible wrong number six hours in.
W_D=${W_D:?set W_D}                    # training size
W_CAP=${W_CAP:?set W_CAP}              # per-model cap, MINUTES, already GPU-scaled
W_BUDGET=${W_BUDGET:?set W_BUDGET}     # per-cell wall budget, HOURS
W_ROUNDS=${W_ROUNDS:?set W_ROUNDS}
W_PERROUND=${W_PERROUND:?set W_PERROUND}
W_GPUCLASS=${W_GPUCLASS:?set W_GPUCLASS}   # v100 | h100 -- ASSERTED against the real device
W_TAG=${W_TAG:?set W_TAG}              # cell-name prefix, e.g. w310_d100k_h100
OUT=$K/outputs/w310
JOB=${SLURM_ARRAY_TASK_ID:?this script is an array job}
CELL="${W_TAG}_r${JOB}"

mkdir -p "$OUT/$CELL" "$K/logs" || exit 1
cd "$SNAP" || exit 1
export PYTHONPATH="$SNAP:$SNAP/experiments" MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp
mkdir -p /tmp/$USER/mpl /tmp/$USER/tmp
export PATH="/grid/wsbs/home_norepl/christen/.local/bin:$PATH"
export CLAUDE_BIN=/grid/wsbs/home_norepl/christen/.local/bin/claude
# Set UNCONDITIONALLY, not with :-, so an LLM_MODEL in the submitting shell cannot win under
# --export=ALL. A pooled readout refuses cells that did not share a proposer model.
export LLM_MODEL=claude-opus-4-5
export AL_RC_MODE=aug          # never set once, and it cost 0.032 genomic r in silence
export AL_ONECYCLE_FULL=1
export AL_ARCH_CONTEXT=none    # its tiers describe the HUMAN standard; propose.py refuses them on yeast
# THE YEAST STANDARD. albench/yeast/standard.py fixes SHIFT_MAX=0: the 150 bp DREAM window has
# no flank to slide over, so a shift pads with ZEROS, and the variable region sits at a fixed
# distance from the TATA box. The trainer defaults AL_SHIFT_MAX to 10 and (in the pinned
# snapshots) honours the override only inside `if args.wide:`, which a yeast run never enters.
# This export is the only thing between these cells and +-10 bases of zero padding.
export AL_SHIFT_MAX=0

# ---- fail loudly, before spending a GPU-hour ---------------------------------------------
command -v claude >/dev/null || { echo "w310: claude CLI not on PATH -- a missing proposer exits 0 and reads as a finished run"; exit 1; }
[ -x "$PY" ] || { echo "w310: venv python missing at $PY"; exit 1; }
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
echo "GPU: $GPU_NAME"
# The cap is sized for a class. --constraint should make a mismatch impossible, so this is the
# check that the premise held rather than a check that the scheduler works. An H100 running a
# V100-sized cap gets 4x what every other cell got and nothing downstream would flag it as
# anything but an unusually good cell.
case "$(echo "$GPU_NAME" | tr '[:upper:]' '[:lower:]')" in
  *"$W_GPUCLASS"*) : ;;
  *) echo "w310: FAILED -- cap ${W_CAP}min is sized for $W_GPUCLASS but this node has '$GPU_NAME'"; exit 1 ;;
esac

CORPUS=$SNAP/outputs/yeast_corpus/pair_GluGly_d${W_D}.npz
VAL=$SNAP/outputs/yeast_corpus/val_glugly20k.npz
[ -s "$CORPUS" ] || { echo "w310: corpus missing: $CORPUS"; exit 1; }
[ -s "$VAL" ]    || { echo "w310: val missing: $VAL"; exit 1; }

echo "pinned sha: $(cat "$K/w300/PINNED_SHA")  dirty_md5: $(grep -o '"working_tree_diff_md5": "[^"]*"' "$K/w300/PINNED_PROVENANCE.json" | cut -d'"' -f4)"
echo "cell=$CELL D=$W_D cap=${W_CAP}min budget=${W_BUDGET}h rounds=$W_ROUNDS x $W_PERROUND  class=$W_GPUCLASS"
"$PY" -c "import albench,sys; assert albench.__file__.startswith('$SNAP'), albench.__file__; print('albench:', albench.__file__)" || exit 1

# The intent stamp. config.json already records every arg and each meta records gpu/time_cap_s/
# D/shift_max_used, so this adds no fact that is not independently recoverable -- it exists so
# the REASONING (which axis, what the cap was derived from, which direction the rounds cut
# biases) travels with the cell instead of living only in this comment block.
cat > "$OUT/$CELL/w300_group.json" <<JSON
{
  "wave": "w310",
  "axis": "training_size",
  "question": "does a yeast architecture search at D=100k beat one at D=30k, where the search is saturated (541 models -> 1 residual cluster)?",
  "cell": "$CELL",
  "D": $W_D,
  "arm": "base",
  "gpu_class_pinned": "$W_GPUCLASS",
  "gpu_name": "$GPU_NAME",
  "model_max_min": $W_CAP,
  "budget_hours": $W_BUDGET,
  "rounds": $W_ROUNDS,
  "per_round": $W_PERROUND,
  "cap_basis": "yeast-grounded: y230 ran D=30k at 20 min/model on H100; scaled by the yeast-MEASURED D-factor 2.76 (tb253 per-arch 30k->100k: 2.43-2.92x; the module's (100000/30000)^0.87 = 2.757 agrees) -> 55 min, used 60. V100 = 4x (tb253 yeast-measured 2.36-4.29x, mean 3.2x), NOT GPU_FACTORS' human-derived 5.0x.",
  "cap_equal_censoring": "60 min is the cap at which 62% of projected D=100k models complete, matching the 62% non-truncation actually observed in the 541 D=30k H100 models. The module default 45 min would complete only 54%, making D=100k MORE censored than D=30k and biasing the size contrast against the hypothesis under test.",
  "cap_cross_check": "time_budget.recommended_cap_min(30000,'V100') = 78.9 min vs y230v's independently chosen 80 -- the exponent transfers; only the human base constant (45 min, 240bp models) needed replacing.",
  "model_count_matched": "budgets are sized to deliver the SAME number of models as the D=30k cells (median 15), NOT more: cell-best is a MAX over a cell's models, so a longer cell is flattered on the primary endpoint.",
  "baseline_to_beat": "tb253 fixed architectures at D=100k: dream_rnn mean val r 0.8750 (max 0.8755), mean val_contrast_recovered 1.3050 (max 1.3195); next best c07 0.8719 / 1.2222.",
  "contrast_is_recorded_not_selected": "selection is on val_pearson (mean over the two conditions); val_contrast_recovered is stamped per model and is a post-hoc endpoint. There is no contrast-selection flag and adding one would mean editing pinned code.",
  "control": "D=30000 cells in this same wave, same code, are the matched control for code drift against the 39 y230/y230v cells built on snapshot 66b8608 (which stamps neither D nor shift_max_used).",
  "pinned_sha": "$(cat "$K/w300/PINNED_SHA")",
  "snapshot": "$SNAP",
  "slurm_job": "${SLURM_ARRAY_JOB_ID:-na}_${SLURM_ARRAY_TASK_ID:-na}",
  "qos": "${SLURM_JOB_QOS:-na}",
  "node": "$(hostname)",
  "stamped_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
}
JSON

# Stagger the first LLM call so several cells starting in the same second do not take the
# whole array out with one rate-limit (exit 75).
sleep $(( (JOB - 1) * 75 ))

# ---- run, with the stop-and-reload path actually wired ----------------------------------
# The trap/background/re-wait idiom is copied verbatim from orchestration/dispatcher.py
# sbatch_text(), which is the only place in this repo where SIGUSR1 requeue is known to work.
# --signal=B:USR1@300 sends USR1 to the BATCH SHELL, not to the trainer, so without this trap
# the signal is delivered to bash and the trainer never hears it. `wait` returns as soon as the
# trap runs, so a single wait would exit the script while the trainer was still checkpointing.
trap 'echo "[trap] USR1: asking the trainer to checkpoint and requeue"; kill -USR1 "$CHILD" 2>/dev/null' USR1

# `< /dev/null` is load-bearing even though this script reads no manifest on stdin: an LLM CLI
# the trainer spawns will happily consume whatever stdin it inherits. Wave 1 of y230 delivered
# 6 cells of 18 while exiting 0:0 for exactly this reason.
"$PY" -u -m albench.arch_search.arch_autoresearch \
  --task yeast \
  --reservoir_cache "$CORPUS" \
  --val_cache "$VAL" \
  --D "$W_D" \
  --out_dir "$OUT/$CELL" \
  --rounds "$W_ROUNDS" --per_round "$W_PERROUND" \
  --max_params 6000000 \
  --model_max_min "$W_CAP" \
  --budget_hours "$W_BUDGET" \
  --requeue --resume < /dev/null &
CHILD=$!
RC=0
while kill -0 "$CHILD" 2>/dev/null; do wait "$CHILD"; RC=$?; done

echo "### cell=$CELL rc=$RC"
echo "$CELL	$W_D	$W_GPUCLASS	$RC	$(date -Is)" >> "$OUT/cell_exit_codes.tsv"
# 75 is the loop's own rate-limit exit. Recorded so a readout can tell a drained cell from a
# finished one -- both otherwise look like a complete cell that exited 0.
exit $RC
