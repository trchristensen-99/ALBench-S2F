#!/bin/bash
#SBATCH --job-name=c1_smoke
#SBATCH --partition=gpuq
#SBATCH --account=cshlsbs
#SBATCH --qos=slow_nice
#SBATCH --gres=gpu:1
#SBATCH --constraint=h100
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=02:00:00
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/c1_smoke_%j.log
source /grid/koo/home/christen/nov25_extra/bin/c1_common.sh
.venv/bin/python -u /grid/koo/home/christen/nov25_extra/bin/retrain_top8.py \
  --reservoir_cache /grid/wsbs/home_norepl/christen/ALBench-S2F/outputs/grid_pools/k562_nested/genomic_d300000.npz \
  --D 300000 --k 8 --seeds 3 --task 0 --smoke 3 \
  --out_dir /grid/koo/home/christen/nov25_extra/outputs/c1_smoke
