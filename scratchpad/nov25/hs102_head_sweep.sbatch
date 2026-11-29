#!/bin/bash
# hs102: how the two heads should be attached, which is the axis the single-cell study
# never had.
#
# The architecture loop is saturated -- curated 20 configurations score the same as a
# random 20 of the same pool, and K = 20 is within 0.000 of the full stack at 100k -- so
# searching the trunk again is pushing on the part that does not move. What has never been
# swept is the part that only exists in the two-cell setting: where the cells separate and
# how much each one weighs.
#
#   shared      one head; the cells differ only in a final linear read-out of one
#               representation. The cheapest possible sharing.
#   split       an independent copy of the whole head per cell on the shared trunk. The
#               middle point between one model and two.
#   plus_diff   shared head with a third output supervised directly on K562 - HepG2,
#               rather than the delta being read off two cell predictions.
#
# crossed with the HepG2 loss weight, because equal weighting is an assumption rather than
# a finding: the two cells have different label variance, and a 1:1 loss does not mean a
# 1:1 contribution to the gradient.
#
# Judged on the DELTA. All three will score similarly per cell -- that is what a shared
# trunk does -- and the whole point of the two-cell design is the difference between them.
#SBATCH --job-name=hs102
#SBATCH --partition=gpuq
#SBATCH --account=cshlsbs
#SBATCH --qos=slow_nice
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=1-00:00:00
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/hs102_%A_%a.log
#SBATCH --array=0-8%9
set -euo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
cd "$REPO"
export PYTHONPATH="$PWD:$PWD/experiments" ALBENCH_REPO="$REPO"
export ALBENCH_EVAL_MULTICELL="$KOO/eval_multicell"
export MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp HP_ALLOW_UNSTAMPED=1
mkdir -p "$KOO/logs" "$KOO/outputs/hs102" /tmp/$USER/mpl /tmp/$USER/tmp

MODES=(shared split plus_diff)
WEIGHTS=(0.5 1.0 2.0)
i=$SLURM_ARRAY_TASK_ID
M=${MODES[$(( i % 3 ))]}
W=${WEIGHTS[$(( i / 3 ))]}
POOL="$KOO/pools_multicell/genomic_d300000.multicell.npz"
TAG="genomic_d30000_${M}_w${W}"

[ -f "$POOL" ] || { echo "hs102: no multicell genomic pool"; exit 1; }
echo "hs102: heads=$M hepg2_weight=$W on genomic 30k"

.venv/bin/python scratchpad/nov25/bench33_dual.py \
  --D 30000 --cfg e500_wd2 --pool "$POOL" \
  --heads-mode "$M" --hepg2-weight "$W" \
  --seeds 0=102236470,1=102236471,2=102236472 --save-weights \
  --out-root "$KOO/outputs/hs102/${TAG}"
echo "hs102 $TAG done"
