#!/bin/bash
#SBATCH --job-name=cx181
#SBATCH --partition=gpuq
#SBATCH --account=cshlsbs
#SBATCH --qos=slow_nice
#SBATCH --gres=gpu:1
#SBATCH --constraint=h100
# bamgpu23 advertises gpu:h100:4 but hands concurrent jobs the same busy device:
# it silently killed all 24 tasks of arm c1 (job 4609161) and 10 of mine.
#SBATCH --exclude=bamgpu23
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=16:00:00
#SBATCH --array=0-9%6
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/cx181_%A_%a.log
set -euo pipefail
source /grid/koo/home/christen/nov25_extra/bin/cx_common.sh
.venv/bin/python -u /grid/koo/home/christen/nov25_extra/bin/cx181_cameo_on_oracle_dec21.py \
  --pack /grid/koo/home/christen/nov25_extra/bin/cameo_arch_pack.json \
  --reservoir_cache /grid/wsbs/home_norepl/christen/ALBench-S2F/outputs/grid_pools/k562_nested/genomic_d300000.npz \
  --out_dir /grid/koo/home/christen/nov25_extra/outputs/cx181 \
  --D 300000 --seeds 2 --epochs 300 --max_min 330 --with_legnet --task ${SLURM_ARRAY_TASK_ID}
