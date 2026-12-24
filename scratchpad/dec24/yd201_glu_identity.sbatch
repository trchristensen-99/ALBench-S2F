#!/bin/bash
# yd201: is Vaishnav's complex-media "Glu" the same measurement as our "Glu"? Overlap decides.
#SBATCH --job-name=yd201
#SBATCH --partition=cpuq
#SBATCH --account=cshlsbs
#SBATCH --qos=cpuq_base
#SBATCH --cpus-per-task=2
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/yd201_%j.log
set -euo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen
cd "$REPO"
export PYTHONPATH="$PWD:$PWD/experiments"
mkdir -p "$KOO/nov25_extra/outputs/yd200"
.venv/bin/python scratchpad/dec24/yd201_glu_identity.py \
  --ours "$KOO/nov25_extra/yeast_deboer/Glu.txt.gz" \
  --theirs "$KOO/vaishnav2022/complex_media_training_data_Glu.txt" \
  --out "$KOO/nov25_extra/outputs/yd200/glu_identity.json"
