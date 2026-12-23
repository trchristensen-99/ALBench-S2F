#!/bin/bash
# ar129: iterate on the AutoResearch LOOP, not on the models it proposes.
#
# The loop is supposed to supply the diverse half of the student ensemble, and it has been
# judged against a tuned LegNet that it loses to. Reading the code, three things made that
# comparison unfair, and all three were invisible in the output:
#
#   1. THE INPUT STANDARD WAS NEVER ON. `--flank_ctx`/`--shift_max` default to -1, so `wide`
#      is false and `one_hot(seqs, 240)` ZERO-PADS a 200-bp insert to 240. The reference
#      LegNet sees 20 real plasmid bases per side, worth about +0.07 r. Earlier runs passed
#      `--seq_len 240` without `--flank_ctx`, which buys the width and none of the context --
#      so "flanking context did not help" was never a test of flanking context.
#   2. THE EPOCH BUDGET WAS THE PROPOSER'S. Without AL_RECIPE_MODE the proposer picks, and
#      defaults to 80, against the tuned LegNet's 800 at 10k. Same shape as the menu bug
#      found yesterday: a horizon that only applies when nothing else states one.
#   3. THE FULL-CONTROL NOTE SAID 200. It was a literal while the arrays were 240 wide, so a
#      model that sized anything off it failed to build and was discarded as a bad proposal
#      rather than read as a broken prompt. Fixed; both notes now take seq_len.
#
# So the 2x2 below is the experiment: input standard on/off crossed with epoch budget
# tuned/proposer, two replicates, because the loop's single-run sd is about 0.008 and the
# gaps being chased are of that order.
#
# MODEL COUNT IS HELD FIXED at rounds x per_round, not the wall clock. An 800-epoch arm fits
# fewer models into a fixed hour budget, and best-of-N rises with N, so a wall-clock-matched
# comparison would quietly be a comparison of N.
#
# --full_control is deliberately OFF here: it bypasses sample_train, which is where the tuned
# recipe is injected, so the epoch axis would be inert in exactly the arms meant to test it.
#SBATCH --job-name=ar129
#SBATCH --partition=gpuq
#SBATCH --account=cshlsbs
# GPU type is opt-in via AR_CONSTRAINT, not a header. As a header it overrode every
# untyped submission -- jobs launched deliberately without a type still arrived with
# Features=h100 and waited behind busy H100s while V100s sat free. With resume and
# requeue a slower card costs continuations, not models, so it is no longer worth
# waiting for one.
# GPU fits fewer models into the same train-time budget, so the fixed
# model count this arm depends on would become a comparison of N.
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G   # measured: peak 5.9G; H100 kept, the budget caps train time
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/ar129_%A_%a.log
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --signal=B:USR1@300
set -euo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
cd "$REPO"
export AL_MAX_PARAMS="${AR_MAX_PARAMS:-40000000}"
export PYTHONPATH="$PWD:$PWD/experiments" ALBENCH_REPO="$REPO"
export ALBENCH_EVAL_MULTICELL="$KOO/eval_multicell"
export MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp HP_ALLOW_UNSTAMPED=1
# The proposer writes the architectures, so its capability bounds the whole search. This
# defaulted to sonnet while the reference searches on this task used Opus agents -- a
# cheaper model guessing at designs is the one difference that affects every proposal in
# every round, and it was never stated anywhere in the run metadata.
export LLM_MODEL="${LLM_MODEL:-claude-opus-4-5}"
# The proposer shells out to `claude`, which is not on a compute node's PATH. pa118 set
# CLAUDE_BIN; the dispatcher prepends PATH. Set both, since which one is honoured depends on
# the call path, and a miss costs a whole cell: the loop retries, fails identically each
# round, and aborts after the data is already loaded.
export PATH="/grid/wsbs/home_norepl/christen/.local/bin:$PATH"
# Which ACCOUNT the proposer spends from. Running many cells at once exhausts one
# account's session limit and every cell then dies on "the CLI did not answer -- You've hit
# your session limit", which looks like a code fault in sacct but is a quota. AR_ACCOUNT=cshl
# points this cell at the second account's config dir, so a wave of cells can be split
# across both instead of racing for one.
if [ "${AR_ACCOUNT:-lab}" = "cshl" ]; then
  export CLAUDE_BIN=/grid/koo/home/christen/bin_claude_cshl
  export CLAUDE_CONFIG_DIR=/grid/koo/home/christen/.claude_cshl
  export PATH="/grid/koo/home/christen:$PATH"
else
  export CLAUDE_BIN=/grid/wsbs/home_norepl/christen/.local/bin/claude
fi
command -v claude >/dev/null || { echo "ar129: claude CLI not on PATH"; exit 1; }
mkdir -p "$KOO/logs" "$KOO/outputs/ar129" /tmp/$USER/mpl /tmp/$USER/tmp

# Prove the proposer can answer before spending the allocation on data loading. This must
# come after the mkdir above: an earlier version wrote its probe into a directory that did
# not exist yet and reported "the CLI did not answer".
AUTH=/tmp/$USER/tmp/ar129_auth.txt
echo "Reply with the word OK." | timeout 180 "$CLAUDE_BIN" -p --model "$LLM_MODEL" >"$AUTH" 2>&1 \
  || { echo "ar129: the CLI did not answer -- $(tail -2 "$AUTH" 2>/dev/null)"; exit 1; }
echo "ar129: proposer reachable ($(tr -d '\n' <"$AUTH" | cut -c1-40))"

# The menu loses to LegNet at 30k (-0.021) and 100k (-0.027) but ties at 10k -- and every
# architecture in it was discovered AT 10k and never re-searched. Searching at the size the
# models will be trained at is the obvious first explanation, and AR_D makes it testable.
D="${AR_D:-10000}"
i=$SLURM_ARRAY_TASK_ID
# 0-7: the 2x2 x 2 replicates.  8-10: rounds-vs-breadth at a fixed model count.
if [ "$i" -lt 8 ]; then
  CTX=$(( (i / 2) % 2 ))      # 0 = no context (the status quo), 1 = the student input standard
  EP=$(( (i / 4) % 2 ))       # 0 = proposer's epochs, 1 = the tuned horizon
  # Context is settled -- worth about +0.07 -- so it is always on and no longer an axis.
  # EPOCHS are NOT settled and must stay one. The CAMEO full-Gosai study (668,946 rows)
  # reports best_epoch 66-115, median 90, where the same author's 30k search needed 240-360:
  # the right horizon FALLS as the dataset grows, so pinning the small-D tuned budget at
  # large D would overtrain. The proposer picks epochs, early stopping keeps it honest, and
  # AR_PIN_EPOCHS=1 forces the tuned horizon if a specific comparison needs it.
  CTX=1
  if [ "${AR_PIN_EPOCHS:-0}" = "1" ]; then EP=1; else EP=0; fi
  # AR_REP_OFFSET gives further independent repeats of the same cell. Two repeats make a
  # range, not a spread, and the reliability test needs the spread: repeating the genomic
  # search moved its ensemble by 0.0299, four times the single-model sd, and whether that is
  # real decides whether a 0.01 difference between corpora is measurable at all.
  REP=$(( (i % 2) + 1 + ${AR_REP_OFFSET:-0} ))
  ROUNDS=3; PER=8
  # One proposer call returns PER proposals, so the LLM quota scales with ROUNDS while the
  # model count scales with ROUNDS x PER. When the quota is the binding constraint -- which
  # it has been, not GPUs -- raising PER buys models for free. AR_PER/AR_ROUNDS make that
  # settable without editing the cell table.
  TAG="ctx${CTX}_ep${EP}_rep${REP}"
else
  CTX=1; EP=1; REP=1
  case $(( i - 8 )) in
    0) ROUNDS=2;  PER=12 ;;   # breadth: two wide rounds
    1) ROUNDS=6;  PER=4  ;;   # iterate: more chances to build on what worked
    2) ROUNDS=12; PER=2  ;;   # iterate harder
    # Any index past the named cells is a plain replicate of the standard shape rather than
    # an unset ROUNDS. With set -u an undefined index killed the cell on an unbound
    # variable AFTER the proposer check had already passed, which reads as a code fault.
    *) ROUNDS=6;  PER=4  ;;
  esac
  # An explicit AR_PER/AR_ROUNDS must override the shape-cell case, not lose to it.
  PER="${AR_PER:-$PER}"; ROUNDS="${AR_ROUNDS:-$ROUNDS}"
  TAG="shape_r${ROUNDS}x${PER}"
  [ "$i" -ge 11 ] && TAG="var_i${i}"
fi

# Guidance style is a real axis of the loop and was not reachable from here, so a sweep over
# it silently ran identical cells. Empty keeps whatever the loop defaults to.
if [ -n "${AR_GUIDANCE:-}" ]; then
  GUIDANCE_ARGS=(--guidance "$AR_GUIDANCE")
  TAG="${TAG}_g${AR_GUIDANCE}"
else
  GUIDANCE_ARGS=()
fi
# A cell told to run without the CAMEO prior should say so in its name, or the control and
# the treatment land in directories that cannot be told apart.
[ "${AR_CONTEXT:-}" = "/dev/null" ] && TAG="${TAG}_noprior"

# A one-cycle schedule only anneals at its END, so validation plateaus in the middle and
# AL_PATIENCE (default 8) breaks out long before the schedule finishes. Without this, the
# 800-epoch arm would be truncated -- the exact handicap this arm exists to remove. Set for
# BOTH arms so the only difference between them is the epoch count.
export AL_ONECYCLE_FULL=1
# THE REVERSE-COMPLEMENT PROTOCOL. train_one defaults to AL_RC_MODE=consistency (train on the
# average of the forward and reverse-complement losses, two forward passes). docs/
# LEGNET_VS_LOOP_AND_NEXT_ARMS.md measured that against the oracle's and the bank's protocol
# (AL_RC_MODE=aug: flip half the samples, one pass) with the same LegNet and recipe at 30k:
# genomic r 0.8416 against 0.8736, OOD 0.338 against 0.387. The loop arms that switched it on
# (rr40, lv40) moved the 30-model stack from 0.8744 to 0.8865 and every best single model
# above 0.871. No ar129 cell sets it, so every cell in this archive carries that handicap.
# Not defaulted ON only because a running cell resumes into the same directory and would then
# hold models trained two ways; set AR_RC=aug on every NEW cell.
if [ -n "${AR_RC:-}" ]; then
  export AL_RC_MODE="$AR_RC"
  TAG="${TAG}_rc${AR_RC}"
else
  echo "ar129: WARNING AL_RC_MODE unset -> the RC-consistency loss, measured at -0.032 genomic r on the LegNet at 30k. Set AR_RC=aug for new cells."
fi
# pa118 hit the per-model wall-clock cap on 4% of its models at 200 bp; the context arm is
# 240 bp and correspondingly slower, so the cap is raised to keep it from binding on one arm
# and not the other.
# --reservoir_cache is REQUIRED and --out_dir is the flag's real name; an earlier launch
# passed neither and all eleven cells died in two seconds.
# The per-model wall clock is what really bounds the search space. The PI's loop found its
# best models at 7-18M params and 240-360 epochs; none of those fits in 30 minutes, so a
# 30-minute cap silently excludes the whole region where his winners live and the search
# cannot find them however many draws it takes. Raised, and exposed so it can be swept.
# The reference search used a 330-minute per-model limit. Ours was 30. Scale with D, since
# a model at 300k is several times slower than the same model at 10k.
case "$D" in
  10000)  DEFAULT_MODEL_MIN=60;  DEFAULT_BUDGET_H=20 ;;
  30000)  DEFAULT_MODEL_MIN=120; DEFAULT_BUDGET_H=24 ;;
  100000) DEFAULT_MODEL_MIN=240; DEFAULT_BUDGET_H=36 ;;
  300000) DEFAULT_MODEL_MIN=330; DEFAULT_BUDGET_H=48 ;;
  *)      DEFAULT_MODEL_MIN=120; DEFAULT_BUDGET_H=24 ;;
esac
ARGS=(--rounds "$ROUNDS" --per_round "$PER" --D "$D" --style reflect --resume
      --budget_hours "${AR_BUDGET_HOURS:-$DEFAULT_BUDGET_H}"
      --model_max_min "${AR_MODEL_MAX_MIN:-$DEFAULT_MODEL_MIN}"
      --max_params "${AR_MAX_PARAMS:-40000000}"
      # 341 architectures already tried on THIS task by the reference searches, scored,
      # with their parameter counts and converged epochs -- failures included, since a
      # leaderboard that hides them invites repeats. The proposer starts from what is known
      # instead of rediscovering it; the file names the database for anything deeper.
      --context_file "${AR_CONTEXT:-$KOO/bin/cameo_digest.txt}"
      --reservoir_cache "${AR_POOL:-$REPO/outputs/grid_pools/k562_nested/${SEARCH_CORPUS:-genomic}_d${D}.npz}"
      --n_out "${AR_NOUT:-1}")
# REFINEMENT. Default 0 = the shape every earlier cell ran, so the archive stays comparable.
# AR_ELITES=2 prints the two best architectures as SOURCE and asks for a rising share of the
# proposals to be single-change edits of one of them. Measured reason: across 1,611 models
# this loop proposed 1,594 distinct ideas -- it never refines anything, while in the
# reference search every one of the top 20 is 4-12 single edits deep from a seed and not one
# of its 26 from-scratch designs ever improved on its parent.
if [ "${AR_ELITES:-0}" != "0" ]; then
  ARGS+=(--elites "$AR_ELITES" --local_share "${AR_LOCAL_SHARE:-0.25:0.60}")
  TAG="${TAG}_el${AR_ELITES}"
fi
if [ "$CTX" -eq 1 ]; then
  # The standard, now REALLY read from harness_standard.py. This block used to pass a literal
  # `--flank_ctx 20 --shift_max 10` under a comment claiming it came from the standard, which
  # is worth nothing: when the sw38_ context sweep moves the constant, the cell keeps the old
  # value while its own comment says it is using the new one. A no-op while the standard is
  # 20/10, which is the point -- it costs nothing and stops the comment being a lie.
  # seq_len is still derived from these, not passed.
  read -r STD_F STD_S < <(.venv/bin/python -c \
    'from albench.arch_search.harness_standard import FLANK_CTX, SHIFT_MAX; print(FLANK_CTX, SHIFT_MAX)')
  [ -n "${STD_F:-}" ] && [ -n "${STD_S:-}" ] || { echo "ar129: could not read harness_standard"; exit 1; }
  ARGS+=(--flank_ctx "$STD_F" --shift_max "$STD_S")
else
  ARGS+=(--seq_len 200)
fi
if [ "$EP" -eq 1 ]; then
  export AL_RECIPE_MODE=tuned
  # The tuned recipe is per size, as docs/TUNED_LEGNET.md measured it: a schedule that is
  # right at 10k is wrong at 100k, and handing every size the 10k recipe would confound the
  # size axis with a mis-set schedule.
  case "$D" in
    10000)  export AL_TUNED_RECIPE="adamw,0.01,0.4,1024,800,onecycle" ;;   # e800_wd4
    30000)  export AL_TUNED_RECIPE="adamw,0.01,0.2,1024,500,onecycle" ;;   # e500_wd2
    100000) export AL_TUNED_RECIPE="adamw,0.01,0.1,1024,500,onecycle" ;;   # e500
    300000) export AL_TUNED_RECIPE="adamw,0.01,0.05,1024,300,onecycle" ;;  # e300_wd05
    *) echo "ar129: no tuned recipe for D=$D"; exit 1 ;;
  esac
else
  unset AL_RECIPE_MODE || true
fi
# AL_RECIPE_MODE=fixed pins ONE harness recipe for every proposal that does not state its
# own, so a round's eight scores differ by architecture and not by a fresh lr/wd/batch draw.
# It must come after the EP block above, which unsets AL_RECIPE_MODE on the proposer arm.
[ "${AR_RECIPE:-}" = "fixed" ] && { export AL_RECIPE_MODE=fixed; TAG="${TAG}_rfixed"; }

# AL_EMA is read by the loop's trainer and the averaged weights are what validation, early
# stopping and the saved best state all use -- so an EMA arm costs nothing to add. It goes in
# the tag because otherwise an EMA run would overwrite its own control.
if [ -n "${AL_EMA:-}" ] && [ "${AL_EMA}" != "0" ]; then TAG="${TAG}_ema${AL_EMA}"; fi
# Which corpus the SEARCH ran on is part of the cell's identity: the whole point of the
# transfer matrix is comparing architectures found on one corpus against another.
if [ -n "${SEARCH_CORPUS:-}" ] && [ "${SEARCH_CORPUS}" != "genomic" ]; then
  TAG="${TAG}_on-${SEARCH_CORPUS}"
fi
[ "$D" != "10000" ] && TAG="${TAG}_d${D}"
[ "${AR_NOUT:-1}" != "1" ] && TAG="${TAG}_n${AR_NOUT}"
OUT="$KOO/outputs/ar129/$TAG"
echo "ar129 $TAG: model=$LLM_MODEL ctx=$CTX ep=$EP rounds=${ROUNDS}x${PER} recipe=${AL_RECIPE_MODE:-proposer}"
[ -f "$REPO/outputs/grid_pools/k562_nested/${SEARCH_CORPUS:-genomic}_d${D}.npz" ] || {
  echo "ar129: no reservoir cache ${SEARCH_CORPUS:-genomic}_d${D}"; exit 1; }
requeue_self() {
  # Re-submit this cell with the same environment. The loop resumes from $OUT, so nothing
  # trained so far is lost and the next slot continues the same search.
  if [ "${AR_NO_REQUEUE:-0}" = "1" ]; then echo "ar129: requeue suppressed"; return; fi
  echo "ar129: wall or preemption reached; resubmitting to continue from $OUT"
  /cm/shared/apps/slurm/current/bin/sbatch \
    --qos="${AR_QOS:-$SLURM_JOB_QOS}" --partition=gpuq --account=cshlsbs \
    --gres=gpu:1 ${AR_CONSTRAINT:+--constraint=$AR_CONSTRAINT} --exclude=bamgpu23 \
    --time="${AR_TIME:-04:00:00}" --array="${SLURM_ARRAY_TASK_ID}" \
    --export=ALL,AR_D="$D" "$KOO/bin/ar129_loop_design.sbatch" || echo "ar129: resubmit failed"
}
trap requeue_self USR1

.venv/bin/python -m albench.arch_search.arch_autoresearch "${ARGS[@]}" "${GUIDANCE_ARGS[@]}" --out_dir "$OUT" &
LOOP_PID=$!
wait $LOOP_PID
RC=$?
# A clean finish needs no continuation; a signal-killed or preempted run does.
if [ $RC -ne 0 ]; then requeue_self; fi

# Verify the two knobs actually bit, rather than trusting that passing a flag changed
# anything -- which is precisely the failure this whole arm exists to undo.
.venv/bin/python - "$OUT" "$CTX" "$EP" <<'PY'
import glob, json, sys
from pathlib import Path
out, ctx, ep = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
# Keys as the loop actually writes them: val_pearson and epochs_trained. An earlier version
# looked for val_r and epochs, found neither, and killed three runs that had 24-31 trained
# models on disk. So this reports what it can and fails ONLY on a configuration it can prove
# wrong -- a check that cannot find its field has learned nothing and must not end the job.
metas = []
for m in glob.glob(str(out / "*_meta.json")):
    try:
        metas.append(json.load(open(m)))
    except Exception:
        pass
trained = [m for m in metas if m.get("val_pearson") is not None]
if not trained:
    print(f"ar129: WARNING {len(metas)} metas, none with val_pearson -- cannot verify the arm")
    raise SystemExit(0)
import os
eps = [m["epochs_trained"] for m in trained if m.get("epochs_trained")]
vp = sorted(m["val_pearson"] for m in trained)
print(
    f"ar129: {len(trained)} trained models, epochs {min(eps, default='?')}-{max(eps, default='?')}, "
    f"val_pearson max {vp[-1]:.4f} median {vp[len(vp) // 2]:.4f}"
)
# The epoch budget is the one thing these metas CAN settle, so it stays enforced -- but
# against the recipe THIS cell was given, not a constant. The tuned recipe is per size
# (800 at 10k, 500 at 30k and 100k), so a hardcoded 800 failed every 30k and 100k cell
# AFTER it had trained its models correctly.
want = int(os.environ.get("AL_TUNED_RECIPE", "adamw,0,0,0,800,x").split(",")[4])
if ep == 1 and eps and max(eps) < 0.875 * want:
    raise SystemExit(
        f"ar129: tuned arm reached only {max(eps)} epochs against {want} -- recipe ignored")
if ep == 0 and eps and min(eps) > 400:
    raise SystemExit(f"ar129: proposer arm trained to {min(eps)}; it was to choose its own")
PY
echo "ar129 $TAG done"
