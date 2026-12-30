#!/bin/bash
# Run one landscape readout (human hb215 or yeast yb216) as a CPU job.
#
# WHY a CPU job and not a login-node python: both scripts hold the full prediction matrix for
# ~800 models over ~29k validation rows in memory and run tens of thousands of NNLS fits. That is
# exactly the kind of work that put a 4,774%-CPU process on bamdev4 in December. No GPU is needed:
# every model's predictions are already on disk.
#
#   sbatch scripts/analysis/hb215_yb216_landscape.sbatch human
#   sbatch scripts/analysis/hb215_yb216_landscape.sbatch yeast
#SBATCH --job-name=landscape
#SBATCH --partition=cpuq
#SBATCH --qos=cpuq_base
#SBATCH --account=cshlsbs
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --exclude=bamgpu23
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/landscape_%x_%j.log
set -uo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
K=/grid/koo/home/christen/nov25_extra
cd "$REPO" || exit 1
export PYTHONPATH="$REPO:$REPO/experiments" MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp K="$K"
mkdir -p /tmp/$USER/mpl /tmp/$USER/tmp "$K/logs"
WHICH="${1:-human}"
case "$WHICH" in
  human) "$REPO/.venv/bin/python" scripts/analysis/hb215_human_landscape_dec30.py \
           --out "$K/outputs/hb215_dec30.json" ;;
  human_minor) "$REPO/.venv/bin/python" scripts/analysis/hb215_human_landscape_dec30.py \
           --rowset minor --out "$K/outputs/hb215_minor_dec30.json" ;;
  yeast) "$REPO/.venv/bin/python" scripts/analysis/yb216_yeast_landscape_dec30.py \
           --out "$K/outputs/yb216_dec30.json" ;;
  rowset_check) "$REPO/.venv/bin/python" scripts/analysis/hb215_rowset_identity_dec30.py ;;
  *) echo "unknown target: $WHICH"; exit 2 ;;
esac
echo "landscape $WHICH exit=$?"
