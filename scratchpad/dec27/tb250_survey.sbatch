#!/bin/bash
# Ask the stored artefacts both questions before buying either answer with a GPU.
# CPU only: this reads JSON, it does not train. Login nodes are off limits for both.
#SBATCH --job-name=tb250
#SBATCH --partition=cpuq
#SBATCH --qos=cpuq_base
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:40:00
#SBATCH --exclude=bamgpu23
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/tb250_%j.log
set -uo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
cd "$REPO" || exit 1
export PYTHONPATH="$PWD:$PWD/experiments" MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp
mkdir -p /tmp/$USER/mpl /tmp/$USER/tmp "$KOO/dec27"

echo "############ survey: yeast cost, y230 denominator, human pairing ############"
.venv/bin/python "$KOO/dec27/tb250_survey.py" \
  --yeast "$KOO/outputs/y230" \
  --human "$KOO/outputs/ar195" \
  --out   "$KOO/dec27/tb250_survey.json"

echo
echo "############ cap_audit on the YEAST metas (3.2b: the constants are human-fitted) ############"
.venv/bin/python scripts/analysis/cap_audit.py "$KOO/outputs/y230"

echo
echo "############ what time_budget.py currently RECOMMENDS for yeast ############"
.venv/bin/python -c "import sys; sys.path.insert(0,'.'); from albench.core.time_budget import recommended_cap_min as r; [print(f'  D={D:>9,} H100 {r(D,\"H100\"):>8.1f} min   V100 {r(D,\"V100\"):>8.1f} min') for D in (30000,100000,600000)]"
echo DONE_tb250
