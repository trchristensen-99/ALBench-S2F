#!/bin/bash
# ar195: restart the architecture search MULTI-CONDITION (K562 + HepG2, exactly two outputs),
# varying the LOOP SETUP across cells so we learn what produces DIFFERENT architectures.
#
# WHY A LOOP-SETUP EXPERIMENT AND NOT MORE MODELS. Across 307 models and 27 cells, prediction
# r was 0.9392 within a cell against 0.9394 between cells, and residual r 0.7132 against
# 0.7064. Re-running one cell produced as much functional diversity as changing the loop. The
# one axis that moved anything was ROUND WIDTH: shape_r2x12 sat at 0.634 residual r and
# supplied all eight of the most complementary pairs. So width is the primary axis here and
# every other axis is measured against it -- and two cells are plain REPLICATES of the ends of
# the width ladder, because without them a between-cell difference cannot be told from the
# re-run noise that has swallowed every previous comparison.
#
# MODEL COUNT IS HELD FIXED at 8 for every 300k cell (rounds x per_round), not the wall clock.
# Best-of-N rises with N, so a wall-clock-matched comparison would quietly be a comparison of
# N, and a width ladder is exactly where that would bite: wide rounds finish sooner.
#
# WHAT WIDTH MEANS MECHANICALLY. The proposals inside one round share a single context and
# cannot see each other, so a 1x8 cell structurally CANNOT refine -- it gets no feedback step
# at all -- while 8x1 is seven feedback steps deep. --elites is inert in round 0 for the same
# reason, which is a property of width, not a confound to remove.
#
# EVERY SETTING BELOW WAS SILENTLY WRONG AT SOME POINT THIS WEEK, so this cell asserts them
# from the run's OWN config.json at the end, and ar195_verify.py reads them from every cell
# while the wave is live. A launcher that prints what it meant to pass is precisely what hid
# the sonnet default for 139 cells, the unset RC mode, and the AR_PER clobber.
#SBATCH --job-name=ar195
#SBATCH --partition=gpuq
#SBATCH --account=cshlsbs
#SBATCH --gres=gpu:1
# UNTYPED gres. On slow_nice a TYPED request (gpu:h100:1) charges the per-type counter while
# MaxJobsPU=40 is what actually binds, so the typed form reaches ~20 cards and the untyped
# form reaches 40. GPU TYPE is opt-in through AR_CONSTRAINT, used only by the 600k anchors;
# the 300k wave deliberately takes whatever is free, which today is V100.
#SBATCH --exclude=bamgpu23
# bamgpu23 advertises four healthy H100s and fails every CUDA init -- probed directly, a bare
# matmul still fails. It is the only idle H100 node, so an unexcluded job lands there first.
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/ar195_%A_%a.log
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --signal=B:USR1@300
set -euo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
cd "$REPO"
export PYTHONPATH="$PWD:$PWD/experiments" ALBENCH_REPO="$REPO"
export ALBENCH_EVAL_MULTICELL="$KOO/eval_multicell"
export MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp HP_ALLOW_UNSTAMPED=1
mkdir -p "$KOO/logs" "$KOO/outputs/ar195" /tmp/$USER/mpl /tmp/$USER/tmp

# The proposer writes the architectures, so its capability bounds the whole search. This
# defaulted to sonnet for 139 cells and nothing in the run metadata recorded it.
export LLM_MODEL="${LLM_MODEL:-claude-opus-4-5}"
export PATH="/grid/wsbs/home_norepl/christen/.local/bin:$PATH"
if [ "${AR_ACCOUNT:-lab}" = "cshl" ]; then
  export CLAUDE_BIN=/grid/koo/home/christen/bin_claude_cshl
  export CLAUDE_CONFIG_DIR=/grid/koo/home/christen/.claude_cshl
  export PATH="/grid/koo/home/christen:$PATH"
else
  export CLAUDE_BIN=/grid/wsbs/home_norepl/christen/.local/bin/claude
fi
command -v claude >/dev/null || { echo "ar195: claude CLI not on PATH"; exit 1; }

# THE REVERSE-COMPLEMENT PROTOCOL. train_one's unset default is `consistency`, measured at
# -0.032 genomic r against `aug` with the same LegNet and recipe at 30k. Leaving it unset is a
# choice and not a neutral one, so it is set here and stamped into args.harness.
export AL_RC_MODE="${AR_RC:-aug}"
# A one-cycle schedule only anneals at its END, so without this the default patience of 8
# breaks out mid-schedule and the model is scored at a learning rate it was never meant to be
# evaluated at.
export AL_ONECYCLE_FULL=1

# THE INPUT STANDARD, READ FROM harness_standard.py RATHER THAN RETYPED. ar129 passes a
# literal `--flank_ctx 20 --shift_max 10` under a comment claiming it comes from the standard;
# if the sw38_ context sweep ever moves the constant, that cell keeps the old value and says
# it is using the new one. This reads the module, so editing harness_standard.py is enough.
read -r STD_F STD_S < <(.venv/bin/python -c \
  'from albench.arch_search.harness_standard import FLANK_CTX, SHIFT_MAX; print(FLANK_CTX, SHIFT_MAX)')
[ -n "${STD_F:-}" ] && [ -n "${STD_S:-}" ] || { echo "ar195: could not read harness_standard"; exit 1; }

D="${AR_D:-300000}"
i=$SLURM_ARRAY_TASK_ID
CTX_FULL="$KOO/bin/ar195_ctx_${D}.txt"
CTX_SIZE="$KOO/bin/ar195_ctx_${D}_sizeonly.txt"

# THE CELL TABLE. Model count = ROUNDS x PER, fixed at 8 for the 300k wave.
#   0-3   the WIDTH ladder, everything else at the archive default. The primary axis.
#   4-5   plain REPLICATES of the ends of that ladder: the re-run baseline any between-cell
#         difference has to beat. Without these the wave cannot be interpreted.
#   6-7   refinement pressure at fixed width.
#   8-9   prompt framing at fixed width.
#   10-11 the CAMEO prior, on and off, at both ends of the width ladder.
#   20-21 the 600k anchors (6 models), H100-only via AR_CONSTRAINT.
EXTRA=()
case "$i" in
  0)  TAG=w1x8;            ROUNDS=1; PER=8; ELITES=2; LOCAL=0.25:0.60; STYLE=reflect;         GUID=none;       CTXF="$CTX_FULL" ;;
  1)  TAG=w2x4;            ROUNDS=2; PER=4; ELITES=2; LOCAL=0.25:0.60; STYLE=reflect;         GUID=none;       CTXF="$CTX_FULL" ;;
  2)  TAG=w4x2;            ROUNDS=4; PER=2; ELITES=2; LOCAL=0.25:0.60; STYLE=reflect;         GUID=none;       CTXF="$CTX_FULL" ;;
  3)  TAG=w8x1;            ROUNDS=8; PER=1; ELITES=2; LOCAL=0.25:0.60; STYLE=reflect;         GUID=none;       CTXF="$CTX_FULL" ;;
  4)  TAG=w1x8_rep2;       ROUNDS=1; PER=8; ELITES=2; LOCAL=0.25:0.60; STYLE=reflect;         GUID=none;       CTXF="$CTX_FULL" ;;
  5)  TAG=w8x1_rep2;       ROUNDS=8; PER=1; ELITES=2; LOCAL=0.25:0.60; STYLE=reflect;         GUID=none;       CTXF="$CTX_FULL" ;;
  6)  TAG=w4x2_el0;        ROUNDS=4; PER=2; ELITES=0; LOCAL=0.25:0.60; STYLE=reflect;         GUID=none;       CTXF="$CTX_FULL" ;;
  7)  TAG=w4x2_el4;        ROUNDS=4; PER=2; ELITES=4; LOCAL=0.40:0.80; STYLE=explore_reflect; GUID=known_good; CTXF="$CTX_FULL" ;;
  8)  TAG=w4x2_explore;    ROUNDS=4; PER=2; ELITES=2; LOCAL=0.25:0.60; STYLE=explore;         GUID=open;       CTXF="$CTX_FULL" ;;
  9)  TAG=w4x2_ensaware;   ROUNDS=4; PER=2; ELITES=2; LOCAL=0.25:0.60; STYLE=reflect;         GUID=known_good; CTXF="$CTX_FULL"
      EXTRA+=(--ensemble_aware --phase_split 2) ;;
  10) TAG=w4x2_noprior;    ROUNDS=4; PER=2; ELITES=2; LOCAL=0.25:0.60; STYLE=reflect;         GUID=minimal;    CTXF="$CTX_SIZE" ;;
  11) TAG=w1x8_noprior;    ROUNDS=1; PER=8; ELITES=2; LOCAL=0.25:0.60; STYLE=reflect;         GUID=minimal;    CTXF="$CTX_SIZE" ;;
  20) TAG=a_w2x3;          ROUNDS=2; PER=3; ELITES=0; LOCAL=0.25:0.60; STYLE=explore;         GUID=open;       CTXF="$CTX_FULL" ;;
  21) TAG=a_w3x2;          ROUNDS=3; PER=2; ELITES=2; LOCAL=0.25:0.60; STYLE=reflect;         GUID=none;       CTXF="$CTX_FULL" ;;
  *)  echo "ar195: no cell $i"; exit 1 ;;
esac
# Env overrides applied AFTER the table so the table cannot silently clobber them -- the ar129
# failure, where a `case` on the array index reset AR_PER/AR_ROUNDS to 6x4 through its `*)`
# fallback and a sweep over loop shape ran identical cells. Each override lands in the tag, so
# an overridden cell cannot share a directory with the cell it came from.
[ -n "${AR_ROUNDS:-}" ]   && { ROUNDS="$AR_ROUNDS"; TAG="${TAG}_r${ROUNDS}"; }
[ -n "${AR_PER:-}" ]      && { PER="$AR_PER";       TAG="${TAG}_p${PER}"; }
[ -n "${AR_ELITES:-}" ]   && { ELITES="$AR_ELITES"; TAG="${TAG}_el${ELITES}"; }
[ -n "${AR_GUIDANCE:-}" ] && { GUID="$AR_GUIDANCE"; TAG="${TAG}_g${GUID}"; }

# TWO OUTPUTS IS THE POINT OF THIS LAUNCHER, so n_out defaults to 2 and a one-column pool is
# refused here rather than 3 minutes into the cell. The loop checks the TRAIN and the VAL
# column counts separately: the multi-condition path died for a week because
# load_chr_train_pool stacked two label columns for training and returned a ONE-column
# validation set, and the resulting error named the val-set size (29,449), which is how it was
# misread as a bad proposal for a week.
NOUT="${AR_NOUT:-2}"
case "$D" in
  300000) DEF_POOL="$KOO/pools_multicell/genomic_d300000.multicell.npz" ;;
  600000) DEF_POOL="$KOO/pools_multicell/ar190_600k/chr_train_all_alleles.multicell.npz" ;;
  *)      DEF_POOL="" ;;
esac
POOL="${AR_POOL:-$DEF_POOL}"
[ -f "$POOL" ] || { echo "ar195: no multi-condition pool for D=$D at '${POOL}'"; exit 1; }
[ -f "$CTXF" ] || { echo "ar195: no context file $CTXF"; exit 1; }
TAG="${TAG}_n${NOUT}_d${D}"
[ -n "${AR_SUFFIX:-}" ] && TAG="${TAG}_${AR_SUFFIX}"
OUT="$KOO/outputs/ar195/$TAG"
mkdir -p "$OUT"

# Prove the proposer answers before spending the allocation on loading 300k sequences and 18
# evaluation sets. Running many cells at once can exhaust one account's session limit, which
# surfaces as "the CLI did not answer" and looks like a code fault in sacct but is a quota.
AUTH=/tmp/$USER/tmp/ar195_auth_$i.txt
echo "Reply with the word OK." | timeout 180 "$CLAUDE_BIN" -p --model "$LLM_MODEL" >"$AUTH" 2>&1 \
  || { echo "ar195: the CLI did not answer -- $(tail -2 "$AUTH" 2>/dev/null)"; exit 1; }
echo "ar195: proposer reachable ($(tr -d '\n' <"$AUTH" | cut -c1-40))"

# NO --model_max_min. Passing it is taken AS GIVEN and bypasses per_model_cap_min entirely, so
# ar190's flat 420 would be applied unchanged to a V100 -- where D=600k needs 727 min and D=300k
# needs 583. That is the same shape as the flat 20-minute cap that truncated 6 of 8
# architectures to 5-112 epochs of 300. Omitting it asks for the MEASURED budget, which scales
# with D (exponent 0.87) and with GPU class (V100 = 5x H100), and the 300k wave runs on V100.
ARGS=(--rounds "$ROUNDS" --per_round "$PER" --D "$D" --resume
      --style "$STYLE" --guidance "$GUID"
      --budget_hours "${AR_BUDGET_HOURS:-720}"
      --max_params "${AR_MAX_PARAMS:-40000000}"
      --reservoir_cache "$POOL" --n_out "$NOUT"
      --flank_ctx "$STD_F" --shift_max "$STD_S"
      --context_file "$CTXF"
      --out_dir "$OUT")
[ "$ELITES" != "0" ] && ARGS+=(--elites "$ELITES" --local_share "$LOCAL")

echo "ar195 $TAG: model=$LLM_MODEL rounds=${ROUNDS}x${PER} (=$((ROUNDS * PER)) models) elites=$ELITES"
echo "ar195   local=$LOCAL style=$STYLE guidance=$GUID n_out=$NOUT D=$D rc=$AL_RC_MODE ctx=$STD_F shift=$STD_S"
echo "ar195   pool=$POOL"
echo "ar195   context=$CTXF"

requeue_self() {
  if [ "${AR_NO_REQUEUE:-0}" = "1" ]; then echo "ar195: requeue suppressed"; return; fi
  echo "ar195: wall or preemption reached; resubmitting to continue from $OUT"
  /cm/shared/apps/slurm/current/bin/sbatch \
    --qos="${AR_QOS:-$SLURM_JOB_QOS}" --partition=gpuq --account=cshlsbs \
    --gres=gpu:1 ${AR_CONSTRAINT:+--constraint=$AR_CONSTRAINT} --exclude=bamgpu23 \
    --time="${AR_TIME:-2-00:00:00}" --array="${SLURM_ARRAY_TASK_ID}" \
    --export=ALL,AR_D="$D" "$KOO/bin/ar195_multicond.sbatch" || echo "ar195: resubmit failed"
}
trap requeue_self USR1

.venv/bin/python -m albench.arch_search.arch_autoresearch "${ARGS[@]}" "${EXTRA[@]}" &
LOOP_PID=$!
wait $LOOP_PID
RC=$?
if [ $RC -ne 0 ]; then requeue_self; fi

# Assert the knobs bit, from the cell's OWN artefacts. Same script the live wave is checked
# with, so a cell that finishes and a cell that is still running are held to one standard.
.venv/bin/python "$KOO/bin/ar195_verify.py" "$OUT" \
  --rounds "$ROUNDS" --per_round "$PER" --elites "$ELITES" --n_out "$NOUT" \
  --flank_ctx "$STD_F" --shift_max "$STD_S"
echo "ar195 $TAG done"
