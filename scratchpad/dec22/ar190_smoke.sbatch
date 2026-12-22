#!/bin/bash
# Prove the 600k corpus loads through the loop's own loader, at the loop's own settings,
# before any GPU cell spends a slot discovering it does not. Checks the three things that
# can only fail at this size: the permutation prefix at D=600,000, the insert length the
# flank encoder assumes, and the memory the one-hot actually takes.
#SBATCH --job-name=ar190smk
#SBATCH --partition=cpuq
#SBATCH --qos=cpuq_base
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/ar190_smoke_%j.log
set -euo pipefail
cd /grid/wsbs/home_norepl/christen/ALBench-S2F
export PYTHONPATH="$PWD:$PWD/experiments" HP_ALLOW_UNSTAMPED=1
export MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp
mkdir -p /tmp/$USER/mpl /tmp/$USER/tmp
.venv/bin/python scripts/../scratchpad/dec22/ar190_smoke.py
