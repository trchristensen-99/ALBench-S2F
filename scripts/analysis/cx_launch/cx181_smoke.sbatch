#!/bin/bash
#SBATCH --job-name=cx181_smoke
#SBATCH --partition=gpuq
#SBATCH --account=cshlsbs
#SBATCH --qos=slow_nice
#SBATCH --constraint=h100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=03:00:00
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/cx181_smoke_%j.log
set -euo pipefail
source /grid/koo/home/christen/nov25_extra/bin/cx_common.sh
.venv/bin/python -u /grid/koo/home/christen/nov25_extra/bin/cx181_cameo_on_oracle_dec21.py \
  --pack /grid/koo/home/christen/nov25_extra/bin/cameo_arch_pack.json \
  --reservoir_cache /grid/wsbs/home_norepl/christen/ALBench-S2F/outputs/grid_pools/k562_nested/genomic_d300000.npz \
  --out_dir /grid/koo/home/christen/nov25_extra/outputs/cx181_smoke \
  --D 20000 --seeds 1 --smoke 3 --max_min 45 --task 0
