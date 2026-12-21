#!/bin/bash
#SBATCH --job-name=cx182_smoke
#SBATCH --partition=gpuq
#SBATCH --account=cshlsbs
#SBATCH --qos=slow_nice
#SBATCH --constraint=h100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=03:00:00
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/cx182_smoke_%j.log
set -euo pipefail
cd /grid/wsbs/home_norepl/christen/ALBench-S2F
.venv/bin/python -u /grid/koo/home/christen/nov25_extra/bin/cx182_crossover_heads_dec21.py \
  --repo /grid/wsbs/home_norepl/christen/ALBench-S2F \
  --data /grid/koo/home/christen/nov25_extra/outputs/mc180/mc180_data.npz \
  --out_dir /grid/koo/home/christen/nov25_extra/outputs/cx182_smoke \
  --selection /grid/koo/home/christen/nov25_extra/outputs/c1_top8_tuned/selection.json \
  --pack /grid/koo/home/christen/nov25_extra/bin/cameo_arch_pack.json \
  --heads 3 --D 20000 --seeds 1 --smoke 3 --max_min 45 --task "${CX_TASK:-0}"
