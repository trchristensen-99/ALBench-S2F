#!/bin/bash
# The free half of the time-budget question, plus the repaired cap_audit against both harnesses.
#SBATCH --job-name=tb254
#SBATCH --partition=cpuq
#SBATCH --qos=cpuq_base
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=00:40:00
#SBATCH --exclude=bamgpu23
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/tb254_%j.log
set -uo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
cd "$REPO" || exit 1
export PYTHONPATH="$PWD:$PWD/experiments" MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp
mkdir -p /tmp/$USER/mpl /tmp/$USER/tmp

echo "############ is the capacity claim a censoring artefact? ############"
.venv/bin/python "$KOO/dec27/tb254_censor.py" --human "$KOO/outputs/ar195" \
  --out "$KOO/dec27/tb254_censor.json"

echo
echo "############ cap_audit, repaired, on the HUMAN metas ############"
.venv/bin/python scripts/analysis/cap_audit.py "$KOO/outputs/ar195" | head -60

echo
echo "############ cap_audit, repaired, on the YEAST metas (was silently 0 rows) ############"
.venv/bin/python scripts/analysis/cap_audit.py "$KOO/outputs/y230" | head -40
echo "cap_audit yeast exit=$?"
echo DONE_tb254
