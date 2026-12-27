#!/bin/bash
# tb253: the yeast noise floor, the yeast time-budget constants, and a PAIRED GPU factor --
# one wave, because one uncapped run with its per-epoch history answers all three. The
# manifest (tb253_manifest.tsv) carries the reasoning and the per-row cost estimate.
#
# TWO ARRAYS, ONE SCRIPT. $ARM is v100 or h100 and selects the manifest rows; the lane is set
# on the command line, not here, so the two arms cannot inherit each other's wall limit. QOS
# and TimeLimit are given together at submission for the reason this session learned three
# times: a wall a QOS refuses parks the job on QOSMaxWallDurationPerJobLimit, which looks
# exactly like ordinary queueing.
#SBATCH --job-name=tb253
#SBATCH --partition=gpuq
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --exclude=bamgpu23
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/tb253_%A_%a.log
set -uo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
MAN=$KOO/dec27/tb253_manifest.tsv
ARCHDIR=$KOO/dec27/archs
ARM=${ARM:?set ARM=v100 or ARM=h100 with --export}
JOB=${SLURM_ARRAY_TASK_ID:?this script is an array job}

cd "$REPO" || exit 1
export PYTHONPATH="$PWD:$PWD/experiments" MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp
mkdir -p /tmp/$USER/mpl /tmp/$USER/tmp
# Set EXPLICITLY, never inherited. AL_RC_MODE was never set once and cost 0.032 genomic r,
# and the run could not say so from its own artefacts.
export AL_RC_MODE=aug
export AL_ONECYCLE_FULL=1

# Pick the JOB-th row of this arm. Comments and blanks are dropped first, so the array index
# is a row of THIS arm rather than of the whole file.
ROW=$(grep -v '^#' "$MAN" | grep -v '^[[:space:]]*$' | awk -v arm="$ARM" '$4==arm' | sed -n "${JOB}p")
if [ -z "$ROW" ]; then echo "no row $JOB for arm $ARM"; exit 1; fi
ARCH=$(echo "$ROW" | awk '{print $1}')
D=$(echo "$ROW"    | awk '{print $2}')
SEEDS=$(echo "$ROW"| awk '{print $3}')
echo "ARM=$ARM row=$JOB arch=$ARCH D=$D seeds=$SEEDS"

# A reference name goes through as a name; anything else is a file in $ARCHDIR, extracted
# from the y230 meta's own `source` field so the wave trains the exact network y230 produced
# rather than a retyped approximation.
#
# bench33_yeast.py builds its output directory out of --arch, so passing an absolute PATH
# there produced `yeast_/grid/koo/.../c01.py_e150_30k_pair_GluGly` -- a tree of empty
# directories, found by the preflight. Run from $ARCHDIR and pass a bare filename.
case "$ARCH" in
  dream_rnn|dream_attn|legnet) ARCHARG="$ARCH" ;;
  *) ARCHARG="$ARCH.py"
     if [ ! -f "$ARCHDIR/$ARCHARG" ]; then echo "missing architecture file $ARCHDIR/$ARCHARG"; exit 1; fi ;;
esac

# Verify the GPU this task actually drew, from the node rather than from the request. The GPU
# class IS the training budget elsewhere in this study, and the whole point of the paired rows
# is that the class is what we say it is.
GOT=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
echo "requested arm=$ARM  got=$GOT"
case "$ARM" in
  v100) echo "$GOT" | grep -qi v100 || { echo "FATAL: asked for V100, got $GOT -- a paired ratio measured on the wrong class is worse than none"; exit 1; } ;;
  h100) echo "$GOT" | grep -qi h100 || { echo "FATAL: asked for H100, got $GOT"; exit 1; } ;;
esac

OUT=$KOO/outputs/tb253/$ARM
mkdir -p "$OUT"
cd "$ARCHDIR" || exit 1

# No --strict_cap, no --base_cap_min, and bench33_yeast.py applies no wall cap of its own:
# these runs are UNCAPPED on purpose. An uncensored epochs-to-best is the quantity
# time_budget.py's constants are meant to be fitted on, and a capped run cannot supply it.
# No `srun`: the Slurm binaries are not on a compute node's PATH (the same reason sbatch is
# called by absolute path from the login node), and `srun` not found exits 127 in two seconds
# while the job records as FAILED -- which is at least loud. The step needs no launcher.
"$REPO/.venv/bin/python" "$REPO/scripts/yeast/bench33_yeast.py" \
  --D "$D" \
  --arch "$ARCHARG" \
  --cfg e150 \
  --seeds "$(echo "$SEEDS" | awk -F, '{s="";for(i=1;i<=NF;i++){s=s (i>1?",":"") (i-1) "=" $i};print s}')" \
  --out-root "$OUT"
rc=$?
echo "exit=$rc"
echo DONE_tb253_${ARM}_${JOB}
exit $rc
