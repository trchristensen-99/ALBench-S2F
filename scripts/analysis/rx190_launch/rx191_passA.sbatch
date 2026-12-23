#!/bin/bash
# Pass A: let ElasticNetCV choose the ensemble from whatever base candidates have landed.
#SBATCH --job-name=rx191pA
#SBATCH --partition=cpuq
#SBATCH --account=cshlsbs
#SBATCH --qos=cpuq_base
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/rx191pA_%j.log
set -euo pipefail
cd /grid/wsbs/home_norepl/christen/ALBench-S2F
.venv/bin/python -u scripts/analysis/rx191_ensemble_assemble_dec22.py \
  --dir /grid/koo/home/christen/nov25_extra/rx191/models/base \
  --data /grid/koo/home/christen/nov25_extra/outputs/mc180/mc180_data.npz \
  --out /grid/koo/home/christen/nov25_extra/rx191/ensemble_passA.npz
