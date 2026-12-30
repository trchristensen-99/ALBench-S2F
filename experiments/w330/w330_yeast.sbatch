#!/bin/bash
# w330 (AXIS: DEPLOYMENT SCALE, WITH THE CLOCK TAKEN OFF THE ANSWER)
#
# WHY THIS SUPERSEDES THE SIZE RUNG w310 IS RUNNING. w310 searches at D=100,000 under a
# 60-minute per-model cap. Two measurements say that is the wrong rung and the wrong cap:
#
#   1. SCALE IS WORTH FAR MORE THAN ARCHITECTURE, AND THE DATA ALREADY EXISTS. The yeast
#      ladder (outputs/yeast_ladder/, ONE fixed architecture, ONE fixed 50,000-row test set,
#      60 epochs at every rung) measured:
#          n=100,000  r_A 0.8406  r_B 0.8261  r_diff 0.2057    2.1 min
#          n=300,000  r_A 0.8803  r_B 0.8635  r_diff 0.2496    6.4 min
#          n=1,000,000 r_A 0.9177 r_B 0.9047  r_diff 0.3338   21.3 min
#      One architecture gains +0.077 mean r from 100k -> 1M. The entire 541-model
#      architecture search at D=30k spans less than that, and w310's best model so far at
#      D=100k is val r 0.8606. We have been searching the cheap axis on the small rung.
#
#   2. THE PAIRED CORPUS IS NESTED AND CLEAN UP TO 600,000, MEASURED NOT ASSUMED
#      (w330_ceiling.py, 2026-12-30): d30k is a prefix of d100k is a prefix of d300k is a
#      prefix of d600k, row for row; 0 duplicate rows in any of them; and 0 of the 20,000
#      val_glugly20k rows appear in any pool. So D is the only thing that changes across
#      these cells. The Glu&Gly ceiling itself is 1,013,124 sequences -- the TRUE
#      intersection of 31,349,363 glucose and 14,829,339 glycerol sequences, so
#      pair_GluGly.tsv is not a capped subset, it is all of it.
#
# ---------------------------------------------------------------------------------------
# THE CAP RULE, WHICH IS THE POINT OF THIS WAVE: THE CAP MUST COVER THE LARGEST MODEL THE
# CELL IS ALLOWED TO PROPOSE, AT THIS D.
#
# ar195 is the counter-example and the reason. 765 models, 56.7% truncated_by_time, and
# corr(log10 params, truncated) = +0.506: 79.8% of its upper-half-params models ran out of
# clock against 33.7% of its lower-half. In that cell "this architecture is worse" and "this
# architecture was cut off" are the same observation, and no readout can separate them.
#
# So instead of picking a round number, each cell here picks (D, max_params) so that the
# projected cost of a model AT the parameter ceiling fits inside the cap. Cost model, fitted
# on 546 yeast H100 models that recorded both train_time_sec and epochs_trained (so sec/epoch
# is a measured rate, recoverable even from a model the clock cut short):
#
#     need(D, P) = sec_per_epoch(30k, P_med) * (D/30,000) * (P/P_med)^0.66 * epochs
#
# with median sec/epoch 8.62 s at D=30,000, median P 3.8M, and the yeast schedule's median
# epochs_requested = 100 (p90 = 100, max 110; measured over 414 untruncated yeast models).
# That gives the median architecture a full-schedule need of 280 min at D=600,000, and at
# each cell's parameter ceiling:
#
#     d600k  P<=12M  ->  280 * (12/3.8)^0.66 = 588 min   cap 600   <- fits
#     d300k  P<=30M  ->  140 * (30/3.8)^0.66 = 546 min   cap 600   <- fits
#     d100k  P<=12M  ->   47 * (12/3.8)^0.66 =  98 min   cap 600   <- fits 6x over
#
# One cap, 600 minutes, on every cell; what varies is how much model and how much data that
# cap is spent on. 600 min is 10x w310's 60 and 30x the 20 min that left 38.1% of y230's 541
# models truncated. Against the full measured y230 architecture distribution projected to
# D=600,000, a 600-min cap completes ~64% -- better than the 62% the live wave accepts at its
# own smaller rung -- and the remaining tail is the pathologically slow proposals, not the
# large ones, which is exactly the entanglement we are trying to remove.
#
# WHAT I COULD NOT MAKE TRUE: a cap that leaves <10% of the WHOLE proposal distribution
# truncated at D=600,000 is 2,112 min/model (35 h). At ~10 models per cell that is one cell
# per 350 GPU-hours and the budget is 300 for everything. The cap below is generous for the
# models the cell is allowed to build and honest about the tail it does not cover.
#
# W_MAXPARAMS IS A REAL LEVER, NOT A FORMALITY: w310 runs --max_params 6,000,000 and its own
# log shows three of four round-1 proposals discarded for exceeding it (8.8M, 26.7M, 7.7M).
# The PI's reference models are 7.3-10.1M (teachers) and 45-69M (students). The search could
# not propose a model the size of the thing it is being compared against.
#
#SBATCH --job-name=w330y
#SBATCH --partition=gpuq
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --exclude=bamgpu23
# --requeue + --signal=B:USR1@300 + the trap: the trainer checkpoints every epoch under
# --requeue (arch_autoresearch.py:531, ckpt_dir/train_one.pt) and pauses at the next epoch
# boundary on USR1. With a 600-minute cap a model in flight is worth up to 10 GPU-hours, so
# the wall-clock path matters far more here than it did at a 20-minute cap.
#SBATCH --requeue
#SBATCH --signal=B:USR1@300
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/%x_%A_%a.log
set -uo pipefail

K=/grid/koo/home/christen/nov25_extra
SNAP=$K/w300/repo
PY=/grid/wsbs/home_norepl/christen/ALBench-S2F/.venv/bin/python

W_D=${W_D:?set W_D}
W_CAP=${W_CAP:?set W_CAP}
W_BUDGET=${W_BUDGET:?set W_BUDGET}
W_ROUNDS=${W_ROUNDS:?set W_ROUNDS}
W_PERROUND=${W_PERROUND:?set W_PERROUND}
W_GPUCLASS=${W_GPUCLASS:?set W_GPUCLASS}
W_MAXPARAMS=${W_MAXPARAMS:?set W_MAXPARAMS}
W_TAG=${W_TAG:?set W_TAG}
OUT=$K/outputs/w330
JOB=${SLURM_ARRAY_TASK_ID:?this script is an array job}
CELL="${W_TAG}_r${JOB}"

mkdir -p "$OUT/$CELL" "$K/logs" || exit 1
cd "$SNAP" || exit 1
export PYTHONPATH="$SNAP:$SNAP/experiments" MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp
mkdir -p /tmp/$USER/mpl /tmp/$USER/tmp
export PATH="/grid/koo/home/christen/.local/bin:/grid/wsbs/home_norepl/christen/.local/bin:$PATH"
export LLM_MODEL=claude-opus-4-5
export AL_RC_MODE=aug
export AL_ONECYCLE_FULL=1
export AL_ARCH_CONTEXT=none
# THE YEAST STANDARD: albench/yeast/standard.py fixes SHIFT_MAX=0. The 150-bp DREAM window
# has no flank to slide over, so a shift pads with zeros and moves the variable region
# relative to the TATA box. The trainer defaults to 10 and honours the override only inside
# `if args.wide:`, which a yeast run never enters. This export is the only thing between
# these cells and +-10 bases of zero padding.
export AL_SHIFT_MAX=0

command -v claude >/dev/null || { echo "w330: claude CLI not on PATH -- a missing proposer exits 0 and reads as a finished run"; exit 1; }
[ -x "$PY" ] || { echo "w330: venv python missing at $PY"; exit 1; }
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
echo "GPU: $GPU_NAME"
case "$(echo "$GPU_NAME" | tr '[:upper:]' '[:lower:]')" in
  *"$W_GPUCLASS"*) : ;;
  *) echo "w330: FAILED -- cap ${W_CAP}min is sized for $W_GPUCLASS but this node has '$GPU_NAME'"; exit 1 ;;
esac

CORPUS=$SNAP/outputs/yeast_corpus/pair_GluGly_d${W_D}.npz
VAL=$SNAP/outputs/yeast_corpus/val_glugly20k.npz
[ -s "$CORPUS" ] || { echo "w330: corpus missing: $CORPUS"; exit 1; }
[ -s "$VAL" ]    || { echo "w330: val missing: $VAL"; exit 1; }

echo "pinned sha: $(cat "$K/w300/PINNED_SHA")  dirty_md5: $(grep -o '"working_tree_diff_md5": "[^"]*"' "$K/w300/PINNED_PROVENANCE.json" | cut -d'"' -f4)"
echo "cell=$CELL D=$W_D cap=${W_CAP}min maxparams=$W_MAXPARAMS budget=${W_BUDGET}h rounds=$W_ROUNDS x $W_PERROUND class=$W_GPUCLASS"
"$PY" -c "import albench,sys; assert albench.__file__.startswith('$SNAP'), albench.__file__; print('albench:', albench.__file__)" || exit 1

cat > "$OUT/$CELL/w300_group.json" <<JSON
{
  "wave": "w330",
  "axis": "deployment_scale_x_uncensored_cap",
  "question": "at the deployment scale the corpus actually supports, and with the per-model clock no longer binding on the largest model the cell may propose, how good does a yeast two-condition student get?",
  "cell": "$CELL",
  "D": $W_D,
  "arm": "base",
  "gpu_class_pinned": "$W_GPUCLASS",
  "gpu_name": "$GPU_NAME",
  "model_max_min": $W_CAP,
  "max_params": $W_MAXPARAMS,
  "budget_hours": $W_BUDGET,
  "rounds": $W_ROUNDS,
  "per_round": $W_PERROUND,
  "cap_rule": "cap >= projected full-schedule cost of a model AT this cell's parameter ceiling, at this D. need = 8.62 s/epoch (median of 546 measured yeast H100 models at D=30,000) x (D/30,000) x (P/3.8e6)^0.66 x 100 epochs (median epochs_requested of 414 untruncated yeast models).",
  "cap_projection": "d600k P<=12M -> 588 min; d300k P<=30M -> 546 min; d100k P<=12M -> 98 min. Cap 600 min covers all three.",
  "cap_vs_w310": "w310 ran 60 min at D=100k and y230 ran 20 min at D=30k, where 38.1% of 541 models were truncated_by_time. This is 10x and 30x those.",
  "cap_honest_limit": "a cap leaving <10% of the WHOLE measured proposal distribution truncated at D=600,000 is 2,112 min/model; the budget does not allow it. ~64% of that distribution completes at 600 min, and the uncovered tail is the pathologically slow proposals, not the large ones.",
  "why_not_ar195": "ar195: 765 models, 56.7% truncated, corr(log10 params, truncated)=+0.506, upper-half-params 79.8% truncated vs lower-half 33.7% -- capacity and convergence are the same observation there.",
  "corpus_verified": "pair_GluGly nested 30k<100k<300k<600k row-for-row, 0 duplicate rows, 0 of 20,000 val_glugly20k rows present in any pool (w330_ceiling.py 2026-12-30).",
  "ceiling": "Glu&Gly = 1,013,124 = the TRUE intersection of 31,349,363 Glu and 14,829,339 Gly unique sequences. Gal&Gly reaches 6,624,510 and is the only route to several million.",
  "ladder_evidence": "outputs/yeast_ladder, one fixed architecture, one fixed 50k test set, 60 epochs: 100k->0.8406/0.8261, 300k->0.8803/0.8635, 1M->0.9177/0.9047; r_diff 0.206->0.334.",
  "matched_rung": "w330_d100k_* runs the SAME cap and the SAME parameter ceiling as w330_d600k_*, so the only difference between them is D. w310's D=100k/30k cells remain valid as the more-censored rung.",
  "contrast_is_recorded_not_selected": "selection is on val_pearson (mean over the two conditions); val_contrast_recovered is stamped per model and is a post-hoc endpoint.",
  "pinned_sha": "$(cat "$K/w300/PINNED_SHA")",
  "snapshot": "$SNAP",
  "slurm_job": "${SLURM_ARRAY_JOB_ID:-na}_${SLURM_ARRAY_TASK_ID:-na}",
  "qos": "${SLURM_JOB_QOS:-na}",
  "node": "$(hostname)",
  "restart_count": "${SLURM_RESTART_COUNT:-0}",
  "stamped_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
}
JSON

sleep $(( (JOB - 1) * 75 ))

trap 'echo "[trap] USR1: asking the trainer to checkpoint and requeue"; kill -USR1 "$CHILD" 2>/dev/null' USR1

"$PY" -u -m albench.arch_search.arch_autoresearch \
  --task yeast \
  --reservoir_cache "$CORPUS" \
  --val_cache "$VAL" \
  --D "$W_D" \
  --out_dir "$OUT/$CELL" \
  --rounds "$W_ROUNDS" --per_round "$W_PERROUND" \
  --max_params "$W_MAXPARAMS" \
  --model_max_min "$W_CAP" \
  --budget_hours "$W_BUDGET" \
  --requeue --resume < /dev/null &
CHILD=$!
RC=0
while kill -0 "$CHILD" 2>/dev/null; do wait "$CHILD"; RC=$?; done

echo "### cell=$CELL rc=$RC restart_count=${SLURM_RESTART_COUNT:-0}"
echo "$CELL	$W_D	$W_GPUCLASS	$RC	$(date -Is)" >> "$OUT/cell_exit_codes.tsv"
exit $RC
