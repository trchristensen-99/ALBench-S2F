#!/bin/bash
# y230 / v240: the SAME five arms on V100, with the per-model cap and the per-cell budget
# raised by the measured GPU factor so a V100 cell buys equivalent TRAINING, not equivalent
# WALL-CLOCK.
#
# THE QUESTION HAS NOT CHANGED. y230 asks whether proposer-side choices move a yeast
# architecture search -- whether the DREAM 2022 "Prix Fixe" retrospective beats nothing
# (`base`) or a length-matched domain-free page (`placebo`), with `elites` and `framing`
# secondary. This script adds cells and hardware. It adds no arms, no flags and no opinions.
#
# WHY V100 AT ALL. ~33 V100s are idle; the wave is pinned to H100 only because of the flat
# `--model_max_min 20`. That pin was right, and relaxing it naively is the trap: 20 minutes
# of a V100 buys a fraction of what 20 minutes of an H100 buys, so the same cell config on a
# V100 produces UNDERTRAINED models that read as worse architectures, in whichever arm drew
# the slow card. The fix is to raise the cap by the factor, and to measure the factor.
#
# THE FACTOR IS 2.4-4.3x AT YEAST D=30k, NOT 5.0x. albench/core/time_budget.py's GPU_FACTORS
# says V100=5.0, re-measured 5.02x/4.94x -- at D=75k/300k on HUMAN data. tb253 already ran
# matched architectures, matched seeds and a fixed 150 epochs on BOTH classes at yeast
# D=30k/100k, so the factor at THIS task and size came free from artefacts on disk (32 matched
# pairs; see y230_manifest_v240.tsv for the per-architecture table). Uncontended, it is 2.37x
# (c01) to 4.29x (dream_rnn), mean ~3.2x. 5x would have over-served every V100 cell.
#
#   --model_max_min 80   = 4x. Covers the slowest architecture family measured, so nothing is
#                          MORE truncated on V100 than it was on H100.
#   --budget_hours  16.0 = the ~3.5 h TRAINING part of the 5.0 h cell budget scaled by 4, plus
#                          the ~1.5 h of proposer latency that does not scale with GPU class.
#                          (Measured: the 33 existing cells ran 1:40-6:21 wall against 5.0 h.)
#                          Scaling the whole 5 h would have bought extra ROUNDS, and cell-best
#                          is a MAX over the cell's models.
#
# EVERYTHING ELSE IS HELD, AND IS HELD BY COPY FROM THE WAVE-3 SCRIPT, NOT FROM MEMORY: the
# pinned snapshot (66b8608), corpus and val file, D, --rounds/--per_round, --max_params,
# AL_RC_MODE, AL_ONECYCLE_FULL, AL_ARCH_CONTEXT, AL_SHIFT_MAX, LLM_MODEL, --task yeast.
#
# POOLING IS THE READOUT'S DECISION, AND IT IS STAMPED SO IT CAN BE MADE ON EVIDENCE.
# Output goes to outputs/y230v, NOT outputs/y230, so nothing that globs outputs/y230/y230_*
# sweeps these up silently. Each cell additionally gets a v240_group.json. The per-model meta
# already records `gpu` and `time_cap_s`, and config.json records model_max_min and
# budget_hours, so a later readout can split or pool on recorded fact.
# The direct pooling evidence, also from tb253 (same seed, same 150 epochs, both classes):
# val Pearson delta v100-h100 has mean -0.00104 at D=30k (n=24) and +0.00015 at D=100k (n=8),
# i.e. NO systematic class effect. Per-pair |delta| reaches 0.0355, but that is one unstable
# architecture (c03) at the three seeds whose H100 runs were also anomalous, and it is
# run-to-run instability rather than a class difference; the most stable architecture
# (dream_rnn, 6 seeds) spans |delta| <= 0.0103.
#
# GPU CLASS IS BALANCED ACROSS ARMS, DELIBERATELY. One cell per arm, two for base. The cap
# match is approximate (4x against a 2.4-4.3x spread), so a V100 cell may carry a small
# compute advantage of unknown sign; balanced across arms it is common-mode and cancels in
# every between-arm contrast, surfacing only in the within-arm spread that the 2*sd rule is
# measured against. Concentrating all six on base -- the comparator in all four contrasts --
# would have routed that unknown straight into the contrast.
#
# LANE: slow_nice, where the idle V100s are and where the long wall is free. bio_ai is left
# for the H100-pinned cells that are already running there.
#
# ONE CELL PER ARRAY TASK, and `< /dev/null` on the trainer -- both guards kept from wave 2/3.
# Wave 1 asked for 18 cells and delivered six while exiting 0:0, because the loop's stdin IS
# the manifest and the trainer inherited it and read it to EOF.
#SBATCH --job-name=y230v
#SBATCH --array=1-6%6
#SBATCH --partition=gpuq
#SBATCH --account=cshlsbs
#SBATCH --qos=slow_nice
# UNTYPED --gres plus --constraint, not --gres=gpu:v100:1. A TYPED request charges the
# per-type counter (slow_nice allows gres/gpu:v100=20); the untyped form charges gres/gpu=40
# and MaxJobsPU=40 is what actually binds. --constraint=v100 is what enforces the
# compute-matching premise, so the 80-minute cap can never land on an H100 by luck.
#SBATCH --gres=gpu:1
#SBATCH --constraint=v100
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
# SET IN THE SAME BREATH AS THE QoS, ALWAYS. slow_nice MaxWall is 30-00:00:00, so 24 h clears
# it easily. A TimeLimit above a QoS's MaxWall parks the job on
# QOSMaxWallDurationPerJobLimit forever and reads exactly like ordinary queueing; that has
# cost this project three incidents. 24 h covers the worst case: the 16 h budget trips
# mid-round and the round in flight finishes at up to 4 models x 80 min = 5.3 h.
#SBATCH --time=24:00:00
# slow_nice is preemptible. --requeue plus the --resume the trainer already gets means a
# preempted cell restarts and picks up the designs it has written rather than losing them.
#SBATCH --requeue
#SBATCH --exclude=bamgpu23
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/%x_%A_%a.log
set -uo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
SNAP=$KOO/y230/repo
OUT=$KOO/outputs/y230v
CTXDIR=$SNAP/scratchpad/dec24
# The manifest lives OUTSIDE the pinned snapshot, as waves 2 and 3 did: the pin exists so the
# yeast label source and loss cannot move between cell 1 and cell 39, and writing into $SNAP
# would edit the thing being pinned. CTXDIR points INTO the snapshot, so prixfixe and placebo
# cells get byte-identical context files to the ones the first 33 cells used
# (md5 6407fb81b5b2fb552d9ac38d972a5985 and f6e41dabb6a7b3569eeab04156dd78fa).
MAN=${Y230_MANIFEST:?set Y230_MANIFEST on the sbatch command line (--export=ALL,Y230_MANIFEST=...)}
JOB=${SLURM_ARRAY_TASK_ID:?this script is an array job}

# The two knobs that move with the hardware, named once so the stamp below and the trainer
# call below cannot drift apart.
CAP_MIN=80
BUDGET_H=16.0
GPU_CLASS=v100

mkdir -p "$OUT" "$KOO/logs"
cd "$SNAP" || exit 1
export PYTHONPATH="$SNAP:$SNAP/experiments" MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp
mkdir -p /tmp/$USER/mpl /tmp/$USER/tmp
export PATH="/grid/wsbs/home_norepl/christen/.local/bin:$PATH"
export CLAUDE_BIN=/grid/wsbs/home_norepl/christen/.local/bin/claude
# Set UNCONDITIONALLY, not with :-. The readout refuses a pool whose cells did not share a
# proposer model, and with --export=ALL an LLM_MODEL in the submitting shell would have won.
export LLM_MODEL=claude-opus-4-5
# Set EXPLICITLY, not inherited: AL_RC_MODE was never set once and cost 0.032 genomic r, and
# the run could not say so from its own artefacts.
export AL_RC_MODE=aug
export AL_ONECYCLE_FULL=1
# AL_ARCH_CONTEXT's tiers describe the HUMAN input standard; propose.py refuses them on a
# yeast run, and it is pinned to none so that refusal is never the thing being tested.
export AL_ARCH_CONTEXT=none
# THE YEAST STANDARD, SET HERE BECAUSE THE PIN CANNOT BE MOVED. albench/yeast/standard.py says
# SHIFT_MAX is 0 and says why: the 150 bp DREAM window has no flank to slide over, so a shift
# pads with ZEROS, and the variable region sits at a fixed distance from the TATA box. The
# snapshot's trainer reads AL_SHIFT_MAX with a default of 10 and only honours the override
# inside `if args.wide:`, which a yeast run (flank_ctx = shift_max = -1) never enters, so
# without this export the cells train on 150 bp padded with +-10 zeros and no artefact says
# so. All 415 existing models carry "0"; so must these.
export AL_SHIFT_MAX=0
PY="$REPO/.venv/bin/python"

# A proposer that cannot be found exits rc=0 and reads as a finished run. Refuse instead.
command -v claude >/dev/null || { echo "y230v: claude CLI not on PATH"; exit 1; }
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
echo "GPU: $GPU_NAME"
# --constraint=v100 should make this impossible, but the whole premise of the raised cap is
# the GPU class, so it is checked rather than trusted. An H100 that slipped through would get
# 80 minutes per model -- 4x what every other cell in the study got -- and nothing downstream
# would flag it as anything but a very good cell.
case "$GPU_NAME" in
  *V100*) : ;;
  *) echo "y230v: FAILED -- cap $CAP_MIN min is sized for V100 but this node has '$GPU_NAME'"; exit 1 ;;
esac
echo "pinned sha: $(cat "$KOO/y230/PINNED_SHA")"
echo "manifest:   $MAN"
echo "cap:        ${CAP_MIN}min   budget: ${BUDGET_H}h   (H100 cells: 20min / 5.0h)"
"$PY" -c "import albench,sys; assert albench.__file__.startswith('$SNAP'), albench.__file__; print('albench:', albench.__file__)" || exit 1

CORPUS=$SNAP/outputs/yeast_corpus/pair_GluGly_d30000.npz
VAL=$SNAP/outputs/yeast_corpus/val_glugly20k.npz

# Stagger the first LLM call across tasks. Six searches starting in the same second, next to
# the EvoLoop human arm which is also calling, is how a rate-limit exit 75 takes out a whole
# array at once.
sleep $(( (JOB - 1) * 90 ))

ncells=0
fail=0
# No `case` on the array index anywhere in this script: a case fallback on $SLURM_ARRAY_TASK_ID
# silently clobbered AR_PER/AR_ROUNDS once and the run reported the launcher's intent, not its
# own. The cells for this task come from one table and are echoed before use.
while IFS=$'\t' read -r j cell arm rep extra; do
  [ "$j" = "$JOB" ] || continue
  ncells=$((ncells + 1))
  EXTRA=""
  [ "$extra" = "-" ] || EXTRA=${extra//CTXDIR/$CTXDIR}
  echo "################################################################"
  echo "### job=$JOB cell=$cell arm=$arm rep=$rep extra='$EXTRA'"
  echo "################################################################"
  mkdir -p "$OUT/$cell"
  # The group stamp. config.json already records model_max_min and budget_hours, and each
  # per-model meta already records `gpu` and `time_cap_s`, so this file adds no fact that is
  # not independently recoverable -- it exists so the INTENT (compute-matched, not identical;
  # what factor, measured where) travels with the cell instead of living in a launcher
  # comment that a readout will never open.
  cat > "$OUT/$cell/v240_group.json" <<JSON
{
  "group": "y230v",
  "parent_study": "y230",
  "cell": "$cell",
  "arm": "$arm",
  "rep": $rep,
  "gpu_class_pinned": "$GPU_CLASS",
  "gpu_name": "$GPU_NAME",
  "model_max_min": $CAP_MIN,
  "budget_hours": $BUDGET_H,
  "h100_reference": {"model_max_min": 20, "budget_hours": 5.0},
  "match": "compute-matched, not identical",
  "gpu_factor_used": 4.0,
  "gpu_factor_basis": "tb253 matched arch x seed x 150 epochs on both classes at yeast D=30k/100k; per-epoch v100/h100 = 2.37x (c01) .. 4.29x (dream_rnn), mean ~3.2x uncontended. GPU_FACTORS' 5.0 is a human-data D=75k/300k number and was NOT reproduced here.",
  "budget_rationale": "only the ~3.5h training part of the 5.0h cell budget is scaled by 4; the ~1.5h proposer latency does not scale with GPU class",
  "pooling": "NOT pooled by default. Separate output dir so a readout globbing outputs/y230/y230_* cannot sweep these up. tb253 equal-epoch val r delta v100-h100: mean -0.00104 (D=30k, n=24), +0.00015 (D=100k, n=8) -> no systematic class effect. Arms are balanced across class so any residual is common-mode in every between-arm contrast.",
  "pinned_sha": "$(cat "$KOO/y230/PINNED_SHA")",
  "slurm_job": "${SLURM_ARRAY_JOB_ID:-na}_${SLURM_ARRAY_TASK_ID:-na}",
  "node": "$(hostname)",
  "stamped_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
}
JSON
  # shellcheck disable=SC2086
  # `< /dev/null` is load-bearing, not tidiness. This loop's stdin IS the manifest (see the
  # redirect on `done` below). Without it the trainer -- or any LLM CLI it spawns -- inherits
  # that stdin and reads it to EOF, so the loop gets no further lines and the task silently
  # runs ONE cell and exits 0. That is exactly what wave 1 did: 6 cells delivered of 18.
  "$PY" -u -m albench.arch_search.arch_autoresearch \
    --task yeast \
    --reservoir_cache "$CORPUS" \
    --val_cache "$VAL" \
    --D 30000 \
    --out_dir "$OUT/$cell" \
    --rounds 5 --per_round 4 \
    --max_params 6000000 \
    --model_max_min $CAP_MIN \
    --budget_hours $BUDGET_H \
    --resume \
    $EXTRA < /dev/null
  rc=$?
  echo "### cell=$cell rc=$rc"
  # 75 is the loop's own "rate limited, back off" exit. It is recorded so the readout can tell
  # a short cell from a finished one -- a drained cell exits 0 and looks exactly like a
  # complete one otherwise.
  echo "$cell	$arm	$rep	$rc	$(date -Is)" >> "$OUT/cell_exit_codes.tsv"
  [ $rc -eq 0 ] || fail=$((fail + 1))
  if [ $rc -eq 75 ]; then echo "### rate limited; sleeping 20 min before the next cell"; sleep 1200; fi
done < <(grep -v '^#' "$MAN" | grep -v '^[[:space:]]*$')

echo "y230v job=$JOB cells=$ncells nonzero=$fail manifest=$MAN"
# Wave 1 exited 0 while delivering a third of the design, so "the array exited 0:0" is not
# evidence that the cells ran. One cell per task, so anything other than one is the
# manifest-drain bug returning, and it exits non-zero to say so out loud.
if [ "$ncells" -ne 1 ]; then
  echo "y230v: FAILED -- task $JOB ran $ncells cells, expected exactly 1 (manifest drained?)"
  exit 1
fi
exit 0
