#!/bin/bash
# Stage 4: the tuned MPRA-LegNet student, e300_wd05, on one arm's 739k corpus.
# 300 epochs took 189 min on a V100 at 639k rows; the 11h limit is ~3x the H100 estimate so a
# slow node cannot truncate the schedule. epochs_reached vs epochs_requested is checked in the
# readout, because a truncated recipe has silently distorted two results in this project.
#SBATCH --job-name=rx190trn
#SBATCH --partition=gpuq
#SBATCH --account=cshlsbs
#SBATCH --qos=default
#SBATCH --gres=gpu:1
#SBATCH --constraint=h100
#SBATCH --exclude=bamgpu23
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=11:00:00
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/rx190trn_%A_%a.log
set -euo pipefail
cd /grid/wsbs/home_norepl/christen/ALBench-S2F
MAN=/grid/koo/home/christen/nov25_extra/bin/rx190_train.tsv
read -r TAG DATA OUTDIR SEED < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$MAN")
echo "cell $TAG | data $DATA | out $OUTDIR | seed $SEED"
.venv/bin/python -u scripts/analysis/mc180_train_legnet_multicell_dec21.py \
  --data "$DATA" --out_dir "$OUTDIR" --cfg e300_wd05 --seed "$SEED" --tag "rx190_${TAG}"
