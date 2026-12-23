#!/bin/bash
#SBATCH --job-name=ar195chk
#SBATCH --partition=cpuq
#SBATCH --account=cshlsbs
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:40:00
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/ar195_poolchk_%j.log
set -euo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
cd "$REPO"
export PYTHONPATH="$PWD:$PWD/experiments" ALBENCH_REPO="$REPO"
export ALBENCH_EVAL_MULTICELL="$KOO/eval_multicell"
export MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp HP_ALLOW_UNSTAMPED=1
mkdir -p /tmp/$USER/mpl /tmp/$USER/tmp
P=$KOO/pools_multicell
.venv/bin/python "$KOO/bin/ar195_poolchk.py" \
  "$P/genomic_d300000.multicell.npz|300000|2" \
  "$P/ar190_600k/chr_train_all_alleles.multicell.npz|600000|2"
