#!/bin/bash
#SBATCH --job-name=ye153
#SBATCH --partition=gpuq
#SBATCH --account=cshlsbs
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=12:00:00
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/ye153_%A_%a.log
set -euo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
cd "$REPO"
export PYTHONPATH="$PWD:$PWD/experiments" MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp
mkdir -p "$KOO/logs" "$KOO/outputs/ye153" /tmp/$USER/mpl /tmp/$USER/tmp
# Sizes give the between-model term, seeds give the replicate term; discrimination needs both.
SIZES=(100000 100000 300000 300000 1000000 1000000)
SEEDS=(0 1 0 1 0 1)
i=$SLURM_ARRAY_TASK_ID
N=${SIZES[$i]}; S=${SEEDS[$i]}
.venv/bin/python "$KOO/bin/ye153_dream_classes.py" --n "$N" --seed "$S" --epochs 25 \
  --out "$KOO/outputs/ye153/n${N}_s${S}.json"
