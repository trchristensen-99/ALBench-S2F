#!/bin/bash
# Free questions before expensive ones, and the architectures the floor wave will train.
#SBATCH --job-name=tb251
#SBATCH --partition=cpuq
#SBATCH --qos=cpuq_base
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --exclude=bamgpu23
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/tb251_%j.log
set -uo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
cd "$REPO" || exit 1
export PYTHONPATH="$PWD:$PWD/experiments" MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp
mkdir -p /tmp/$USER/mpl /tmp/$USER/tmp

.venv/bin/python "$KOO/dec27/tb251_prep.py" \
  --human   "$KOO/outputs/ar195" \
  --yeast   "$KOO/outputs/y230" \
  --archdir "$KOO/dec27/archs" \
  --out     "$KOO/dec27/tb251_prep.json"
echo DONE_tb251
