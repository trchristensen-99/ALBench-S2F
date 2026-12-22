#!/bin/bash
#SBATCH --job-name=cx182h3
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
#SBATCH --array=0-12%10
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/cx182_h3_%A_%a.log
set -euo pipefail
cd /grid/wsbs/home_norepl/christen/ALBench-S2F
.venv/bin/python -u /grid/koo/home/christen/nov25_extra/bin/cx182_crossover_heads_dec21.py \
  --repo /grid/wsbs/home_norepl/christen/ALBench-S2F \
  --data /grid/koo/home/christen/nov25_extra/outputs/mc180/mc180_data.npz \
  --out_dir /grid/koo/home/christen/nov25_extra/outputs/cx182 \
  --selection /grid/koo/home/christen/nov25_extra/outputs/c1_top8_tuned/selection.json \
  --pack /grid/koo/home/christen/nov25_extra/bin/cameo_arch_pack.json \
  --heads 3 --D 300000 --data_seed 0 --seeds ${CX_SEEDS:-1} \
  --max_min 300 --task ${SLURM_ARRAY_TASK_ID} ${CX_EXTRA:-}
