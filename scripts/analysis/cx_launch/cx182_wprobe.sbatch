#!/bin/bash
# Gradient-share probe: 3 heads with the third cell down-weighted.
# Separates "the third cell is a useful auxiliary task" from "the third cell takes a third of
# the gradient". At w=0.5 the K562 share is 1/2.5 = 0.40, between the 3-head 1/3 and the
# 2-head 1/2, while the auxiliary task is still present. If K562 r tracks the SHARE, the
# head-count effect is an allocation effect; if it tracks the TASK, it is not.
#SBATCH --job-name=cx182wp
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
#SBATCH --array=0-2
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/cx182_wprobe_%A_%a.log
set -euo pipefail
cd /grid/wsbs/home_norepl/christen/ALBench-S2F
.venv/bin/python -u /grid/koo/home/christen/nov25_extra/bin/cx182_crossover_heads_dec21.py \
  --repo /grid/wsbs/home_norepl/christen/ALBench-S2F \
  --data /grid/koo/home/christen/nov25_extra/outputs/mc180/mc180_data.npz \
  --out_dir /grid/koo/home/christen/nov25_extra/outputs/cx182 \
  --selection /grid/koo/home/christen/nov25_extra/outputs/c1_top8_tuned/selection.json \
  --heads 3 --D 300000 --data_seed 0 --seeds 1 \
  --sknsh_weight ${CX_W:-0.5} \
  --max_min 300 --task ${SLURM_ARRAY_TASK_ID}
