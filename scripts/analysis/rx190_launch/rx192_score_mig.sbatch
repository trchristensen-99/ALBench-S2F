#!/bin/bash
# Pool scoring on MIG slices. Inference is small-memory and embarrassingly parallel, so a
# 12GB slice runs it fine, and bamgpu18's 28 slices are usually idle while every full H100
# is contended. Routing scoring here keeps the whole-GPU nodes for training, which is the
# work that actually needs them.
#SBATCH --job-name=rx192mig
#SBATCH --partition=migq
#SBATCH --account=cshlsbs
#SBATCH --qos=mig
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=3
#SBATCH --mem=40G
#SBATCH --time=06:00:00
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/rx192mig_%A_%a.log
set -euo pipefail
cd /grid/wsbs/home_norepl/christen/ALBench-S2F
B=/grid/koo/home/christen/nov25_extra/rx191/models/base
C=/grid/koo/home/christen/nov25_extra/rx191/cache
POOL=${RX_POOL:?}; TAG=${RX_TAG:?}; NSH=${RX_NSHARDS:?}
read -r -a MEM <<< "${RX_MEMBERS:?}"
# task -> (member, shard); members vary fastest so every member starts at once.
M=${MEM[$((SLURM_ARRAY_TASK_ID % ${#MEM[@]}))]}
SH=$((SLURM_ARRAY_TASK_ID / ${#MEM[@]}))
# The array has to be exactly members x shards. One task too many and SH runs off the end of
# the pool; one too few and a shard of the pool is never scored, with nothing downstream that
# would notice a hole. Neither is visible in the output, so refuse here.
WANT=$(( ${#MEM[@]} * NSH ))
if [ "${RX_FIT_BASIS:-0}" != "1" ] && [ "${SLURM_ARRAY_TASK_COUNT:-$WANT}" != "$WANT" ]; then
  echo "rx192mig: --array has ${SLURM_ARRAY_TASK_COUNT} tasks, need $WANT (${#MEM[@]} members x $NSH shards)" >&2
  exit 1
fi
BASIS=$C/basis_${TAG}_${M}.npz
if [ "${RX_FIT_BASIS:-0}" = "1" ]; then
  .venv/bin/python -u scripts/analysis/rx192_score_pool_dec22.py \
    --pool "$POOL" --member "$B/rx191_base_${M}.pt" --meta "$B/rx191_base_${M}_meta.json" \
    --out /dev/null --basis "$BASIS" --fit_basis_only --batch 2048
  exit 0
fi
.venv/bin/python -u scripts/analysis/rx192_score_pool_dec22.py \
  --pool "$POOL" --member "$B/rx191_base_${M}.pt" --meta "$B/rx191_base_${M}_meta.json" \
  --out "$C/${TAG}_${M}_sh${SH}.npz" --basis "$BASIS" \
  --shard "$SH" --n_shards "$NSH" --batch 2048
