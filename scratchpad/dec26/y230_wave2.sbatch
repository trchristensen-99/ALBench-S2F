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
# WAVE 2 (2026-12-26). The first submission asked for 18 cells and delivered SIX, one per array
# task, and still exited 0 -- so it read as a finished design rather than a third of one. The
# cause is in this script, not in the loop: the `while read` loop below is fed the manifest on
# STDIN, and the trainer it calls inherits that stdin and drains it. The first matching cell of
# each task therefore consumed every remaining manifest line, the loop saw EOF, and each task
# printed `cells=1 nonzero=0`. That is why the six cells that ran are exactly the FIRST row of
# each of the six tasks (base_r1..r4 from tasks 1-4, prixfixe_r4 from task 5, placebo_r4 from
# task 6) and why no second cell has an exit code. Fixed two ways, belt and braces: the trainer
# is given `< /dev/null` so it can never eat the manifest again, and this wave puts ONE cell on
# each array task so a repeat of the bug costs nothing.
#
# WHAT THIS WAVE ADDS: the 12 cells the first wave never ran -- prixfixe r1-r3, placebo r1-r3,
# elites r1-r3, framing r1-r3. Together with the six already on disk that completes the design
# exactly as specified: base x4, prixfixe x4, placebo x4, elites x3, framing x3 = 18.
#
# COMPARABILITY IS THE WHOLE POINT, so nothing below this comment changed: the same PINNED_SHA
# snapshot (66b8608), the same corpus and val file, the same D, --rounds/--per_round,
# --max_params, --model_max_min, --budget_hours, the same AL_RC_MODE/AL_ONECYCLE_FULL/
# AL_ARCH_CONTEXT, the same AL_SHIFT_MAX=0 that all 57 existing models carry in their stamp,
# the same LLM_MODEL, and the same --task yeast. Only the manifest and the array shape differ.
# The readout (scratchpad/dec24/y230_readout.py) pre-committed its endpoints, so an added cell
# that differed in any of those would not be poolable with the six that exist.
#
# LANE. Measured 2026-12-26, not assumed: slow_nice is at its MaxJobsPU of 40 with 26 pending
# (all ar195), default has 1 of 8 and is wanted for the EvoLoop human arm, fast is 4h-capped.
# koolab/bio_ai has MaxJobsPU 8 and ZERO of mine running, so eight tasks start at once; %8
# holds the array at that cap and the remaining four follow as slots free.
#
# COST. 12 cells x --budget_hours 5 = 60 GPU-h hard ceiling; expected ~15-25 GPU-h, which is
# what the first wave actually spent per cell (0.8-5 h, 2-18 models, median ~9).
#SBATCH --job-name=y230b
#SBATCH --array=1-12%8
#SBATCH --partition=gpuq
#SBATCH --account=koolab
#SBATCH --qos=bio_ai
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=20:00:00
#SBATCH --exclude=bamgpu23
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/y230b_%A_%a.log
set -uo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
SNAP=$KOO/y230/repo
OUT=$KOO/outputs/y230
CTXDIR=$SNAP/scratchpad/dec24
# The wave-2 manifest lives OUTSIDE the pinned snapshot on purpose: the pin exists so the yeast
# label source and loss cannot move between cell 1 and cell 18, and writing a new file into
# $SNAP would edit the thing being pinned. CTXDIR still points into the snapshot, so prixfixe
# and placebo get byte-identical context files to the ones the first wave used.
MAN=$KOO/y230/y230_manifest_wave2.tsv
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
  # 75 is the loop's own "rate limited, back off" exit. It is not a reason to abandon the rest
  # of this task's cells, and it is recorded so the readout can tell a short cell from a
  # finished one -- a drained cell exits 0 and looks exactly like a complete one otherwise.
  echo "$cell	$arm	$rep	$rc	$(date -Is)" >> "$OUT/cell_exit_codes.tsv"
  [ $rc -eq 0 ] || fail=$((fail + 1))
  if [ $rc -eq 75 ]; then echo "### rate limited; sleeping 20 min before the next cell"; sleep 1200; fi
done < <(grep -v '^#' "$MAN" | grep -v '^[[:space:]]*$')

echo "y230b job=$JOB cells=$ncells nonzero=$fail"
# Wave 1 exited 0 while delivering a third of the design, so "the array exited 0:0" is not
# evidence that the cells ran. This wave puts exactly one cell on each task, so anything other
# than one is the manifest-drain bug returning, and it exits non-zero to say so out loud.
if [ "$ncells" -ne 1 ]; then
  echo "y230b: FAILED -- task $JOB ran $ncells cells, expected exactly 1 (manifest drained?)"
  exit 1
fi
exit 0
