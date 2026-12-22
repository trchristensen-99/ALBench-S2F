#!/bin/bash
# Stage 2: oracle_v3 labels for the rows a rule chose out of an UNLABELLED mixture pool.
# Only the chosen rows go through the oracle; labelling all 300k candidates would cost 6x
# more for labels that 2 of every 3 rows never use.
#SBATCH --job-name=rx190lab
#SBATCH --partition=gpuq
#SBATCH --account=cshlsbs
#SBATCH --qos=slow_nice
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --constraint=h100
#SBATCH --exclude=bamgpu23
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/rx190lab_%A_%a.log
set -euo pipefail
cd /grid/wsbs/home_norepl/christen/ALBench-S2F
MAN=/grid/koo/home/christen/nov25_extra/bin/rx190_label.tsv
read -r TAG SEL OUT < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$MAN")
echo "cell $TAG | $SEL -> $OUT"
.venv/bin/python -u scripts/label_pool.py --in "$SEL" --out "$OUT"
echo DONE_RX190_LABEL
