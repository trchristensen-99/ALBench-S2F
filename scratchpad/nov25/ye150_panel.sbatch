#!/bin/bash
# ye150: the yeast eval panel, scored by discrimination the way the human one was.
#
# Cells vary pair and size, with two seeds each, so the panel can be scored on BOTH axes a
# discrimination ratio needs: between-cell spread, and the replicate spread from re-seeding
# the same cell. Without the second seed a set that merely looks variable is
# indistinguishable from one that separates training sets.
#SBATCH --job-name=ye150
#SBATCH --partition=gpuq
#SBATCH --account=cshlsbs
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=12:00:00
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/ye150_%A_%a.log
set -euo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
cd "$REPO"
export PYTHONPATH="$PWD:$PWD/experiments" MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp
mkdir -p "$KOO/logs" "$KOO/outputs/ye150" /tmp/$USER/mpl /tmp/$USER/tmp

PAIRS=(GalGly GalGly GalGly GalGly GluGly GluGly GluGly GluGly)
SIZES=(100000 100000 300000 300000 100000 100000 300000 300000)
SEEDS=(0 1 0 1 0 1 0 1)
i=$SLURM_ARRAY_TASK_ID
P=${PAIRS[$i]}; N=${SIZES[$i]}; S=${SEEDS[$i]}
F="$KOO/yeast_deboer/pair_${P}.tsv"
[ "$P" = "GalGly" ] && [ -f "$KOO/yeast_deboer/pair_GalGly_full.tsv" ] && F="$KOO/yeast_deboer/pair_GalGly_full.tsv"
[ -f "$F" ] || { echo "ye150: no pair file $F"; exit 1; }

echo "ye150: $P n=$N seed=$S"
.venv/bin/python "$KOO/bin/ye150_yeast_eval_panel.py" \
  --pair-file "$F" --n "$N" --seed "$S" --epochs 40 \
  --out "$KOO/outputs/ye150/${P}_n${N}_s${S}.json"
echo "ye150 done"
