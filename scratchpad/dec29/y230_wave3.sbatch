#!/bin/bash
# y230 WAVE 3: more replicate cells of the five arms already on disk, so the wave's null is a
# null with power behind it instead of a null with three degrees of freedom behind it.
#
# THE QUESTION HAS NOT CHANGED, and nothing in this script may change it. y230 asks whether
# proposer-side choices move a yeast architecture search -- in particular whether giving the
# proposer the DREAM 2022 "Prix Fixe" retrospective (real published findings about this
# organism and this assay) beats giving it nothing (`base`) or a length-matched, domain-free
# page of general ML facts (`placebo`), with `elites` and `framing` as secondary axes. 18
# cells and 247 models exist. The arms came out null once draws were matched. This wave adds
# cells; it adds no arms, no flags and no opinions.
#
# WHY THIS IS WORTH GPU. Two reasons, both measured from the cells' own artefacts, not assumed:
#
#   1. THE UNIT OF ANALYSIS IS THE CELL, SO CELLS ARE WHAT BUY POWER. The pre-committed
#      readout's primary endpoint P1 is cell-best validation Pearson, arm-meaned, judged
#      against 2x the pooled within-arm sd of cell-best across replicate cells. At 4/4/4/3/3
#      cells the arm means have a standard error of about sd/2 -- the same order as the
#      threshold they are tested against -- and the pooled sd is itself estimated from ~3 df
#      per arm, so the threshold wobbles as much as the effect. Going to 10/8/8/6/6 cells cuts
#      the arm-mean standard error by about a third and roughly doubles the df behind the
#      replicate floor. The 2*sd rule is pre-committed and does not move; what moves is how
#      well both sides of it are estimated.
#
#   2. `base` IS BIASED LOW BY MODEL COUNT, ON THE ENDPOINT THAT MATTERS MOST. Cell-best is a
#      MAXIMUM over the models a cell trained, and the cells did not train equal numbers:
#          base      3, 12,  2,  7   (mean  6.0)
#          prixfixe 19, 22, 20, 15   (mean 19.0)
#          placebo  13,  9, 20, 18   (mean 15.0)
#          elites   18, 21, 15       (mean 18.0)
#          framing  17, 10,  6       (mean 11.0)
#      base's four cells are the four that wave 1 delivered before the stdin-drain fix, and
#      they are short. A max over ~6 draws compared against a max over ~19 is a bias against
#      base, i.e. TOWARD a positive result for prixfixe, on P1. base is also the comparator in
#      every one of the four between-arm contrasts. So six of the twenty new cells here are
#      `base`, run with the same full budget every other cell got. This is the "matched draws"
#      the readout's own decision rule asks for, bought rather than assumed.
#
# WHAT IS HELD FIXED, DELIBERATELY AND COMPLETELY. The pinned snapshot (y230/PINNED_SHA =
# 66b8608 -- the yeast label source and loss are being changed next door and must not move
# between cell 1 and cell 38), the corpus and val file, D, --rounds/--per_round, --max_params,
# --model_max_min, --budget_hours, AL_RC_MODE, AL_ONECYCLE_FULL, AL_ARCH_CONTEXT, AL_SHIFT_MAX,
# LLM_MODEL and --task yeast. Those are not copied from the wave-2 script by faith: all 18
# existing cells were read back from their own config.json and every one records
# ('yeast', 30000, 5, 4, 6000000, 20.0, 5.0) and LLM_MODEL 'claude-opus-4-5'. Only the
# replicate index differs. A cell differing in any of these would not be poolable with the 18,
# and the readout would silently average two designs.
#
# GPU CLASS IS PART OF THE DESIGN, NOT OF THE LANE. All 18 existing cells ran H100
# (gres/gpu:h100=1 in sacct). --model_max_min 20 is a FLAT per-model wall cap, which is
# normally the wrong thing (albench/core/time_budget.py scales with D for good reason) and is
# defensible here only because every cell sits at the same D on the same GPU class -- the cap
# then biases against slower architectures identically in every arm instead of biasing one arm
# against another. Put a cell on a V100 and it gets 20 minutes of a ~3x slower card: a
# different number of epochs under the same nominal cap, in one arm only. So H100 is pinned in
# both halves of this wave, and the verifier tallies the class each cell actually drew rather
# than trusting this comment.
#
# ONE CELL PER ARRAY TASK, and `< /dev/null` on the trainer. Wave 1 asked for 18 cells and
# delivered six while exiting 0:0, because this loop's stdin IS the manifest and the trainer
# it spawns inherited that stdin and read it to EOF. Both guards from wave 2 are kept, and the
# task still exits non-zero if it ran anything other than exactly one cell, so a repeat of the
# bug announces itself instead of reading as a finished design.
#
# TWO LANES, ONE SCRIPT. The manifest comes from $Y230_MANIFEST and the QoS, account, array
# shape and GRES are set on the sbatch command line, because wave 3a goes to bio_ai and wave
# 3b to slow_nice and the two differ in nothing else. The directives below are wave 3a's and
# are overridden for 3b at submission. The lane does not reach the model; it decides when a
# cell starts and which fairshare pool is charged.
#SBATCH --job-name=y230c
#SBATCH --array=1-12%8
#SBATCH --partition=gpuq
#SBATCH --account=koolab
#SBATCH --qos=bio_ai
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
# Set in the same breath as the QoS, always. bio_ai's MaxWall is 2 days and slow_nice's is 30,
# so 20h clears both; a TimeLimit over a QoS's MaxWall parks the job on
# QOSMaxWallDurationPerJobLimit forever and reads exactly like ordinary queueing. That has cost
# this project three incidents, and the submission that overrides --qos for wave 3b passes its
# --time in the same command for the same reason.
#SBATCH --time=20:00:00
#SBATCH --exclude=bamgpu23
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/%x_%A_%a.log
set -uo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
SNAP=$KOO/y230/repo
OUT=$KOO/outputs/y230
CTXDIR=$SNAP/scratchpad/dec24
# The manifest lives OUTSIDE the pinned snapshot, as wave 2's did: the pin exists so the yeast
# label source and loss cannot move between cell 1 and cell 38, and writing a new file into
# $SNAP would edit the thing being pinned. CTXDIR still points INTO the snapshot, so prixfixe
# and placebo cells get byte-identical context files to the ones the first 18 cells used
# (md5 6407fb81b5b2fb552d9ac38d972a5985 and f6e41dabb6a7b3569eeab04156dd78fa).
MAN=${Y230_MANIFEST:?set Y230_MANIFEST on the sbatch command line (--export=ALL,Y230_MANIFEST=...)}
JOB=${SLURM_ARRAY_TASK_ID:?this script is an array job}

mkdir -p "$OUT" "$KOO/logs"
cd "$SNAP" || exit 1
export PYTHONPATH="$SNAP:$SNAP/experiments" MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp
mkdir -p /tmp/$USER/mpl /tmp/$USER/tmp
export PATH="/grid/wsbs/home_norepl/christen/.local/bin:$PATH"
export CLAUDE_BIN=/grid/wsbs/home_norepl/christen/.local/bin/claude
# Set UNCONDITIONALLY, not with :- as wave 2 had it. The readout refuses a pool whose cells did
# not share a proposer model, and with --export=ALL an LLM_MODEL that happened to be in the
# submitting shell would have won. All 18 existing cells recorded claude-opus-4-5.
export LLM_MODEL=claude-opus-4-5
# Set EXPLICITLY, not inherited: AL_RC_MODE was never set once and cost 0.032 genomic r, and
# the run could not say so from its own artefacts.
export AL_RC_MODE=aug
export AL_ONECYCLE_FULL=1
# AL_ARCH_CONTEXT's tiers describe the HUMAN input standard; propose.py refuses them on a yeast
# run, and it is pinned to none here so that refusal is never the thing being tested.
export AL_ARCH_CONTEXT=none
# THE YEAST STANDARD, SET HERE BECAUSE THE PIN CANNOT BE MOVED. albench/yeast/standard.py says
# SHIFT_MAX is 0 and says why: the 150 bp DREAM window has no flank to slide over, so a shift
# pads with ZEROS, and the variable region sits at a fixed distance from the TATA box --
# sliding it is a different construct, not an augmentation. The snapshot's trainer reads
# AL_SHIFT_MAX with a default of 10 and only sets it inside `if args.wide:`, which a yeast run
# (flank_ctx = shift_max = -1) never enters, so the first y230 submission trained with +-10
# bases of zero padding and no artefact said so. The repo fix is NOT pulled in here; this one
# export makes the pinned code do the right thing with the pin untouched, and it is stamped,
# because the snapshot's harness tuple already carries AL_SHIFT_MAX -- it was only ever absent
# because nothing set it. All 57 wave-1/2 models carry "0"; so must these.
export AL_SHIFT_MAX=0
PY="$REPO/.venv/bin/python"

# A proposer that cannot be found exits rc=0 and reads as a finished run. Refuse instead.
command -v claude >/dev/null || { echo "y230: claude CLI not on PATH"; exit 1; }
nvidia-smi --query-gpu=name --format=csv,noheader
echo "pinned sha: $(cat "$KOO/y230/PINNED_SHA")"
echo "manifest:   $MAN"
"$PY" -c "import albench,sys; assert albench.__file__.startswith('$SNAP'), albench.__file__; print('albench:', albench.__file__)" || exit 1

CORPUS=$SNAP/outputs/yeast_corpus/pair_GluGly_d30000.npz
VAL=$SNAP/outputs/yeast_corpus/val_glugly20k.npz

# Stagger the first LLM call across tasks. Eight searches starting in the same second, next to
# the EvoLoop human arm which is also calling, is how a rate-limit exit 75 takes out a whole
# array at once.
sleep $(( (JOB - 1) * 90 ))

ncells=0
fail=0
# No `case` on the array index anywhere in this script: a case fallback on $SLURM_ARRAY_TASK_ID
# silently clobbered AR_PER/AR_ROUNDS once and the run reported the launcher's intent, not its
# own. The cells for this task come from one table, read with awk-free `read`, and are echoed
# before use.
while IFS=$'\t' read -r j cell arm rep extra; do
  [ "$j" = "$JOB" ] || continue
  ncells=$((ncells + 1))
  EXTRA=""
  [ "$extra" = "-" ] || EXTRA=${extra//CTXDIR/$CTXDIR}
  echo "################################################################"
  echo "### job=$JOB cell=$cell arm=$arm rep=$rep extra='$EXTRA'"
  echo "################################################################"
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
    --model_max_min 20 \
    --budget_hours 5.0 \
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

echo "y230c job=$JOB cells=$ncells nonzero=$fail manifest=$MAN"
# Wave 1 exited 0 while delivering a third of the design, so "the array exited 0:0" is not
# evidence that the cells ran. One cell per task, so anything other than one is the
# manifest-drain bug returning, and it exits non-zero to say so out loud.
if [ "$ncells" -ne 1 ]; then
  echo "y230c: FAILED -- task $JOB ran $ncells cells, expected exactly 1 (manifest drained?)"
  exit 1
fi
exit 0
