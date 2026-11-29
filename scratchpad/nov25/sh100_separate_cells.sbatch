#!/bin/bash
# sh100: the SEPARATE arm -- one student per cell -- against the joint dual-head one.
#
# The design question is whether a library measured in both cells should be modelled by one
# trunk with two heads or by two independent students. dh95/dh96 give the joint side. This
# gives the other: single-head students trained on one cell's labels only, with everything
# else -- trunk, recipe, input standard, validation set, selection rule -- identical, so
# the only difference is how many cells one trunk serves.
#
# WHY IT IS NOT OBVIOUS EITHER WAY. The evidence pulls both directions. The cell channel is
# worth about +0.52 on the designed endpoint while its CONTENT is worth nothing, which says
# the two tasks are nearly the same task and should share a trunk. But r(K562, HepG2) on
# the designed set is 0.09, which says that on exactly the sequences a designed library is
# made of, the two cells disagree almost completely -- and a shared trunk may average them
# into something that fits neither.
#
# The number that decides it is the DELTA. Two separate students give a delta by
# subtraction, which an earlier result suggests is poor; a joint model predicts it
# directly. Whichever wins, it has to win on the difference, not on the two cells
# separately, because a model can score well in both by learning only what they share.
#
# Runs on the fast and default tiers, which were sitting at zero while slow_nice was capped.
#SBATCH --job-name=sh100
#SBATCH --partition=gpuq
#SBATCH --account=cshlsbs
#SBATCH --qos=fast
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=04:00:00
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/sh100_%A_%a.log
#SBATCH --array=0-5%2
set -euo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
cd "$REPO"
export PYTHONPATH="$PWD:$PWD/experiments" ALBENCH_REPO="$REPO"
export ALBENCH_EVAL_MULTICELL="$KOO/eval_multicell"
export MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp HP_ALLOW_UNSTAMPED=1
mkdir -p "$KOO/logs" "$KOO/outputs/sh100" /tmp/$USER/mpl /tmp/$USER/tmp

RES=(genomic random motif_shared_core)
CELLS=(k562 hepg2)
i=$SLURM_ARRAY_TASK_ID
r=${RES[$(( i % 3 ))]}
c=${CELLS[$(( i / 3 ))]}
# Size from the environment so a second submission can take a different rung on another
# QOS tier instead of duplicating this one -- which is exactly the mistake that produced
# two arrays writing the same six cells.
D=${SH_D:-30000}
CFG=${SH_CFG:-e500_wd2}

POOL=$(ls "$KOO"/pools_multicell/${r}_d*.multicell.npz 2>/dev/null | head -1)
[ -n "$POOL" ] || { echo "sh100: no multicell pool for $r"; exit 1; }
ls "$KOO"/eval_multicell/*val*.multicell.npz >/dev/null 2>&1 || { echo "HepG2 labels missing; run mc94"; exit 1; }
echo "sh100: $r D=$D target=$c (single head, one cell only)"

# Same training seeds as dh95, so joint and separate differ in the head count and nothing
# else -- not even the initialisation draw.
.venv/bin/python scratchpad/nov25/bench33_dual.py \
  --D "$D" --cfg "$CFG" --pool "$POOL" --target "$c" \
  --seeds 0=95236470,1=95236471,2=95236472 --save-weights \
  --out-root "$KOO/outputs/sh100/${r}_d${D}_${c}"
echo "sh100 $r $c done"
