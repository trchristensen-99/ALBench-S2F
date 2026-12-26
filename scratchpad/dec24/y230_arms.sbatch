#!/bin/bash
# y230: do PROPOSER-SIDE choices move a yeast architecture search, and in particular does
# giving the proposer the DREAM 2022 "Prix Fixe" retrospective -- real published findings about
# this organism and this assay -- beat giving it nothing, or giving it a page of true but
# domain-free text?
#
# WHY THIS IS WORTH GPU AT ALL. On the human side the same axis is close to dead: over 126
# models above a 0.95 quality floor, loop shape and prompt framing moved residual correlation
# by -0.0005 against a replicate baseline while corpus identity moved it by -0.2527, and the
# guidance ladder closed at +0.006 at 30k and nothing at 100k. So the design below is built to
# produce a CLEAN NEGATIVE if that is the answer: every arm has independent replicates of the
# identical configuration, the endpoints are pre-committed (y230_readout.py), and a quality
# floor is applied before any diversity number is computed.
#
# THE ARMS (18 cells, 5 arms, D=30k two-condition glucose/glycerol):
#   base      x4   the corrected default prompt, nothing added                 [control]
#   prixfixe  x4   + the Prix Fixe retrospective's findings (real content)     [the question]
#   placebo   x4   + a length-matched, domain-free page of general ML facts    [content control]
#   elites    x3   --elites 4 --local_share 0.25:0.60 (elite handling)         [secondary]
#   framing   x3   --style explore_reflect (prompt framing)                    [secondary]
#
# `placebo` is the arm that makes `prixfixe` readable. Without it a gain cannot be told apart
# from "the prompt got longer and more authoritative", which is the framing axis the human
# wave already found dead -- and a null without it cannot be told apart from "we added text
# nobody read".
#
# WHAT IS HELD FIXED, deliberately: the corpus (one file, hashed in the preflight), D, the
# training code (a snapshot of ONE commit, sha in y230/PINNED_SHA -- the yeast label source
# and loss are being changed next door and must not move between cell 1 and cell 18), the
# per-model wall cap, --max_params, and the number of models per cell. A flat per-model cap is normally the wrong thing (time_budget.py), but every cell here
# is at the SAME D on the SAME GPU class, so the cap cannot bias one arm against another; it
# biases against slower architectures identically everywhere, and the readout counts the
# truncated models per arm so that assumption is checked rather than assumed.
#
# LANE. slow_nice is at its MaxJobsPU of 40 with 27 more pending, default is 8/8 and fast is
# capped on GPUs, all under cshlsbs -- a submission there would pend behind the human wave
# indefinitely. koolab/bio_ai has MaxJobsPU 8 with one of mine running, so SIX array tasks fit
# and start now. Measured before submitting, not assumed.
#
# COST. 18 cells x --budget_hours 5 = 90 GPU-h hard ceiling (the declared budget is 120);
# expected ~45-55 GPU-h, because at D=30k a <=6M-parameter yeast student converges in a few
# minutes of the 20-minute cap.
#SBATCH --job-name=y230
#SBATCH --array=1-6
#SBATCH --partition=gpuq
#SBATCH --account=koolab
#SBATCH --qos=bio_ai
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=20:00:00
#SBATCH --exclude=bamgpu23
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/y230_%A_%a.log
set -uo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
SNAP=$KOO/y230/repo
OUT=$KOO/outputs/y230
CTXDIR=$SNAP/scratchpad/dec24
MAN=$SNAP/scratchpad/dec24/y230_manifest.tsv
JOB=${SLURM_ARRAY_TASK_ID:?this script is an array job}

mkdir -p "$OUT"
cd "$SNAP" || exit 1
export PYTHONPATH="$SNAP:$SNAP/experiments" MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp
mkdir -p /tmp/$USER/mpl /tmp/$USER/tmp
export PATH="/grid/wsbs/home_norepl/christen/.local/bin:$PATH"
export CLAUDE_BIN=/grid/wsbs/home_norepl/christen/.local/bin/claude
export LLM_MODEL="${LLM_MODEL:-claude-opus-4-5}"
# Set EXPLICITLY, not inherited: AL_RC_MODE was never set once and cost 0.032 genomic r, and
# the run could not say so from its own artefacts.
export AL_RC_MODE=aug
export AL_ONECYCLE_FULL=1
# AL_ARCH_CONTEXT's tiers describe the HUMAN input standard; propose.py now refuses them on a
# yeast run, and it is pinned to none here so that refusal is never the thing being tested.
export AL_ARCH_CONTEXT=none
# THE YEAST STANDARD, SET HERE BECAUSE THE PIN CANNOT BE MOVED. albench/yeast/standard.py
# says SHIFT_MAX is 0 and says why: the 150 bp DREAM window has no flank to slide over, so a
# shift pads with ZEROS, and the variable region sits at a fixed distance from the TATA box --
# sliding it is a different construct, not an augmentation. The snapshot's trainer reads
# AL_SHIFT_MAX with a default of 10 and only sets it inside `if args.wide:`, which a yeast run
# (flank_ctx = shift_max = -1) never enters, so the first y230 submission trained its models
# with +-10 bases of zero padding and no artefact said so. The repo fix (2026-12-24,
# harness_standard.harness_shift_max + a trainer that refuses to guess) is NOT pulled in here:
# the pin exists so the yeast label source and loss cannot move between cell 1 and cell 18,
# and this one export makes the pinned code do the right thing with the pin untouched. It is
# also stamped, because the snapshot's harness tuple already carries AL_SHIFT_MAX -- it was
# only ever absent because nothing set it.
export AL_SHIFT_MAX=0
PY="$REPO/.venv/bin/python"

command -v claude >/dev/null || { echo "y230: claude CLI not on PATH"; exit 1; }
nvidia-smi --query-gpu=name --format=csv,noheader
echo "pinned sha: $(cat "$KOO/y230/PINNED_SHA")"
"$PY" -c "import albench,sys; assert albench.__file__.startswith('$SNAP'), albench.__file__; print('albench:', albench.__file__)" || exit 1

CORPUS=$SNAP/outputs/yeast_corpus/pair_GluGly_d30000.npz
VAL=$SNAP/outputs/yeast_corpus/val_glugly20k.npz

# Stagger the first LLM call across tasks. Six searches starting in the same second, next to a
# human wave that is also calling, is how a rate-limit exit 75 takes out a whole array at once.
sleep $(( (JOB - 1) * 90 ))

ncells=0
fail=0
# !! THIS SCRIPT HAS A KNOWN BUG. It is kept unfixed because it is the record of what wave 1
# !! actually ran; do NOT copy it. The fixed version is scratchpad/dec26/y230_wave2.sbatch.
# !! The bug: this loop is fed the manifest on STDIN (see the redirect on `done`), and the
# !! trainer called below inherits that stdin and reads it to EOF. The first matching cell of
# !! each array task therefore consumed every remaining manifest line, the loop saw EOF, and
# !! each task ran ONE cell and exited 0 -- so the array reported 0:0 after delivering 6 of
# !! the 18 cells. The fix is `< /dev/null` on the trainer call. See the dec26 script.
# No `case` on the array index anywhere in this script: a case fallback on $SLURM_ARRAY_TASK_ID
# silently clobbered AR_PER/AR_ROUNDS once and the run reported the launcher's intent, not its
# own. The cells for this task come from one table, read with awk, and are echoed before use.
while IFS=$'\t' read -r j cell arm rep extra; do
  [ "$j" = "$JOB" ] || continue
  ncells=$((ncells + 1))
  EXTRA=""
  [ "$extra" = "-" ] || EXTRA=${extra//CTXDIR/$CTXDIR}
  echo "################################################################"
  echo "### job=$JOB cell=$cell arm=$arm rep=$rep extra='$EXTRA'"
  echo "################################################################"
  # shellcheck disable=SC2086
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
    $EXTRA
  rc=$?
  echo "### cell=$cell rc=$rc"
  # 75 is the loop's own "rate limited, back off" exit. It is not a reason to abandon the rest
  # of this task's cells, and it is recorded so the readout can tell a short cell from a
  # finished one -- a drained cell exits 0 and looks exactly like a complete one otherwise.
  echo "$cell	$arm	$rep	$rc	$(date -Is)" >> "$OUT/cell_exit_codes.tsv"
  [ $rc -eq 0 ] || fail=$((fail + 1))
  if [ $rc -eq 75 ]; then echo "### rate limited; sleeping 20 min before the next cell"; sleep 1200; fi
done < <(grep -v '^#' "$MAN" | grep -v '^[[:space:]]*$')

echo "y230 job=$JOB cells=$ncells nonzero=$fail"
exit 0
