#!/bin/bash
# yl151: the condition ladder again, recording MSE as well as Pearson, for all three pairs.
#
# The ladder recorded r only. r is scale-free, so it cannot say whether a model is
# systematically off, and the condition CONTRAST has a much smaller spread than either level
# -- so the same MSE means a far worse model on the contrast than on a level. The variances
# are recorded alongside for exactly that reason: an MSE is unreadable without them.
#
# Three pairs rather than two, because Glu/Gal was never run and per-condition coverage needs
# it: GalGly and GluGly between them cover Gal, Gly and Glu, but only Glu/Gal isolates the
# two sugars against each other.
#SBATCH --job-name=yl151
#SBATCH --partition=gpuq
#SBATCH --account=cshlsbs
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=1-00:00:00
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/yl151_%A_%a.log
set -euo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
cd "$REPO"
export PYTHONPATH="$PWD:$PWD/experiments" MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp
mkdir -p "$KOO/logs" "$KOO/outputs/yl151" /tmp/$USER/mpl /tmp/$USER/tmp

PAIRS=(GalGly GalGly GalGly GluGly GluGly GluGly GluGal GluGal GluGal)
SIZES=(100000 300000 1000000 100000 300000 1000000 100000 300000 1000000)
i=$SLURM_ARRAY_TASK_ID
P=${PAIRS[$i]}; N=${SIZES[$i]}
F="$KOO/yeast_deboer/pair_${P}.tsv"
[ "$P" = "GalGly" ] && [ -f "$KOO/yeast_deboer/pair_GalGly_full.tsv" ] && F="$KOO/yeast_deboer/pair_GalGly_full.tsv"
[ -f "$F" ] || { echo "yl151: no pair file $F"; exit 1; }
rows=$(wc -l < "$F")
[ "$rows" -ge "$N" ] || { echo "yl151: $P has $rows rows, cannot fill n=$N"; exit 1; }

echo "yl151: $P n=$N (file has $rows rows)"
.venv/bin/python "$KOO/bin/yeast_ladder.py" \
  --pair-file "$F" --n "$N" --epochs 60 \
  --out "$KOO/outputs/yl151/${P}_n${N}.json"
echo "yl151 $P n=$N done"
