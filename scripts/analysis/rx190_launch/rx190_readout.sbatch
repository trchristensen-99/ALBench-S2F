#!/bin/bash
# Stage 5: the table, the MCB best-set, the realised compositions and the cost curve.
# CPU: it reads meta files and prediction arrays, nothing is trained here.
#SBATCH --job-name=rx190rd
#SBATCH --partition=cpuq
#SBATCH --account=cshlsbs
#SBATCH --qos=cpuq_base
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/rx190rd_%j.log
set -euo pipefail
cd /grid/wsbs/home_norepl/christen/ALBench-S2F
.venv/bin/python -u scripts/analysis/rx190_readout_dec22.py \
  --json /grid/koo/home/christen/nov25_extra/rx190/rx190_readout.json "$@"
