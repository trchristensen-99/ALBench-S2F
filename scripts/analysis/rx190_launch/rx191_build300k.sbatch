#!/bin/bash
# Assemble each reservoir-comparison corpus: the 639k measured base ++ its 300k acquired rows.
#SBATCH --job-name=rx191b3
#SBATCH --partition=cpuq
#SBATCH --account=cshlsbs
#SBATCH --qos=cpuq_base
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/rx191b3_%A_%a.log
set -euo pipefail
cd /grid/wsbs/home_norepl/christen/ALBench-S2F
S=/grid/koo/home/christen/nov25_extra/rx191/sel
D=/grid/koo/home/christen/nov25_extra/rx191/data
RES=(random motif_shared_core mutagenesis_mr10)
R=${RES[$SLURM_ARRAY_TASK_ID]}
.venv/bin/python -u scripts/analysis/rx190_build_arm_data_dec22.py \
  --base /grid/koo/home/christen/nov25_extra/outputs/mc180/mc180_data.npz \
  --sel "$S/lab_rx191_${R}_random_300k.npz" --out "$D/rx191_${R}_random_300k.npz" \
  --n_add 300000 --reservoir "$R" --rule random --rep 1
