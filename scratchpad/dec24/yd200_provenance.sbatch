#!/bin/bash
# yd200: establish the real provenance of the yeast condition-pair files, by measurement.
#
# CPU only, no GPU -- the architecture wave owns the GPUs.
#SBATCH --job-name=yd200
#SBATCH --partition=cpuq
#SBATCH --account=cshlsbs
#SBATCH --qos=cpuq_base
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/yd200_%j.log
set -euo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
cd "$REPO"
export PYTHONPATH="$PWD:$PWD/experiments"
mkdir -p "$KOO/outputs/yd200"
.venv/bin/python scratchpad/dec24/yd200_provenance.py \
  --dir "$KOO/yeast_deboer" \
  --out "$KOO/outputs/yd200/provenance.json"
