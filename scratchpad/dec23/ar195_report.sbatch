#!/bin/bash
# Read the wave's settings back out of its own artefacts, then measure whether its models are
# functionally different. Run as a job, not on a login node.
#SBATCH --job-name=ar195rep
#SBATCH --partition=cpuq
#SBATCH --account=cshlsbs
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/ar195_report_%j.log
set -euo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
cd "$REPO"
export PYTHONPATH="$PWD:$PWD/experiments" MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp
mkdir -p /tmp/$USER/mpl /tmp/$USER/tmp
echo "=============== SETTINGS, FROM EACH CELL'S OWN config.json / labels.npz ==============="
.venv/bin/python "$KOO/bin/ar195_verify.py" "$KOO/outputs/ar195/*" --n_out 2 || true
echo
echo "=============== DIVERSITY: PREDICTION AND RESIDUAL CORRELATION ==============="
.venv/bin/python "$KOO/bin/ar195_diversity.py" "$KOO/outputs/ar195/*" || true
