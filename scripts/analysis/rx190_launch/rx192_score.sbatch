#!/bin/bash
# One forward pass per member over the big pool, cached for BOTH rules. No oracle is
# involved: the oracle sees only the 300k that selection returns.
#SBATCH --job-name=rx192sc
#SBATCH --partition=gpuq
#SBATCH --account=cshlsbs
#SBATCH --gres=gpu:1
#SBATCH --constraint=h100
#SBATCH --exclude=bamgpu23
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/rx192sc_%A_%a.log
set -euo pipefail
cd /grid/wsbs/home_norepl/christen/ALBench-S2F
B=/grid/koo/home/christen/nov25_extra/rx191/models/base
POOL=${RX_POOL:?set RX_POOL}
TAG=${RX_TAG:?set RX_TAG}
MEM=(legnet c1_a07 d1c48_dilresnet c1_a02 c1_a06 c1_a00)
M=${MEM[$SLURM_ARRAY_TASK_ID]}
.venv/bin/python -u scripts/analysis/rx192_score_pool_dec22.py \
  --pool "$POOL" --member "$B/rx191_base_${M}.pt" --meta "$B/rx191_base_${M}_meta.json" \
  --out "/grid/koo/home/christen/nov25_extra/rx191/cache/${TAG}_${M}.npz"
