#!/bin/bash
#SBATCH --job-name=c1_arm
#SBATCH --partition=gpuq
#SBATCH --account=cshlsbs
#SBATCH --qos=slow_nice
#SBATCH --gres=gpu:1
#SBATCH --constraint=h100
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=10:00:00
#SBATCH --array=0-23%12
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/c1_arm_%A_%a.log
source /grid/koo/home/christen/nov25_extra/bin/c1_common.sh
.venv/bin/python -u /grid/koo/home/christen/nov25_extra/bin/retrain_top8.py \
  --reservoir_cache /grid/wsbs/home_norepl/christen/ALBench-S2F/outputs/grid_pools/k562_nested/genomic_d300000.npz \
  --D 300000 --k 8 --seeds 3 --max_min 330 --task ${SLURM_ARRAY_TASK_ID} \
  --out_dir /grid/koo/home/christen/nov25_extra/outputs/c1_top8_tuned
