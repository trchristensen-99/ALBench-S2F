#!/bin/bash
# Verify the AL_SHIFT_MAX fix by MEASUREMENT, on the cluster, where the arms run.
#
# No GPU and no data assets: the thing being measured is which number reaches `shift()`, and
# a 64-row tensor on a CPU answers that as well as a 300k pool on an H100 would. The one
# thing that does need the cluster is the deployed adapter -- `evoloop init` COPIES
# adapter/run.py into the search folder, so the repo being right does not make the running
# arm right, and --cell reads the arm's own artefacts.
#
#   sbatch scripts/analysis/sx240_shift_fix_verify.sbatch [CELL_DIR]
#SBATCH --job-name=sx240
#SBATCH --partition=cpuq
#SBATCH --account=cshlsbs
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --exclude=bamgpu23
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/sx240_%j.log
set -uo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
cd "$REPO" || exit 1
export PYTHONPATH="$REPO:$REPO/experiments" MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp
mkdir -p /tmp/$USER/mpl /tmp/$USER/tmp
# Unset on purpose: the design jobs run with --export=NONE, so this is the environment the
# bug lived in. If anything in the checks below depends on it being set, that is the finding.
unset AL_SHIFT_MAX
CELL="${1:-}"
if [ -n "$CELL" ]; then
  "$REPO/.venv/bin/python" scripts/analysis/sx240_shift_fix_verify_dec24.py --cell "$CELL"
else
  "$REPO/.venv/bin/python" scripts/analysis/sx240_shift_fix_verify_dec24.py
fi
echo "sx240 exit=$?"
