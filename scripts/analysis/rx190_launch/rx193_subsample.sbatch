#!/bin/bash
# Subsample-variance runs: three DISJOINT 100k windows of each strategy's 300k selection,
# one tuned LegNet each, at 739,279 rows.
#
# This is a weaker replicate than the project's definition. A replicate here is normally an
# independent DRAW -- its own pool and its own selection -- because pool-to-pool spread is
# about twice the seed-to-seed spread, so anything narrower understates the error bar. These
# three windows share a parent selection, so they bound the WITHIN-selection term only and
# are reported as subsample variance, never as pool replicates. It is still the first error
# bar this grid has, and the motif-vs-random gap on held-out genomic is 0.004.
#SBATCH --job-name=rx193sub
#SBATCH --partition=gpuq
#SBATCH --account=cshlsbs
#SBATCH --gres=gpu:1
#SBATCH --exclude=bamgpu23
#SBATCH --cpus-per-task=8
#SBATCH --mem=140G
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/rx193sub_%A_%a.log
set -euo pipefail
cd /grid/wsbs/home_norepl/christen/ALBench-S2F
R=/grid/koo/home/christen/nov25_extra/rx191
RES=(random motif_shared_core mutagenesis_mr10)
R_I=$((SLURM_ARRAY_TASK_ID / 3)); REP=$((SLURM_ARRAY_TASK_ID % 3))
S=${RES[$R_I]}; OFF=$((REP * 100000))
TAG="${S}_sub${REP}"
D=$R/data/rx193_${TAG}.npz
if [ ! -s "$D" ]; then
.venv/bin/python -u scripts/analysis/rx190_build_arm_data_dec22.py \
  --base /grid/koo/home/christen/nov25_extra/outputs/mc180/mc180_data.npz \
  --sel "$R/sel/lab_rx191_${S}_random_300k.npz" --out "$D" \
  --n_add 100000 --take slice --offset $OFF \
  --reservoir "$S" --rule random --rep $((REP + 1))
fi
.venv/bin/python -u scripts/analysis/mc180_train_legnet_multicell_dec21.py \
  --data "$D" --out_dir $R/models/subsample --cfg e300_wd05 --seed $((193100 + SLURM_ARRAY_TASK_ID)) \
  --tag "rx193_${TAG}_legnet" --arch legnet
