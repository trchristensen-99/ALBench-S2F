#!/bin/bash
# mix104: the menu-to-LegNet mixing curve, once mx99 has trained the full configuration set.
#
# "Combine them" is not a recipe until it says in what proportion. The endpoints are known
# -- LegNet wins at 30k and 100k, the menu wins at 10k, combined is best at 10k -- and the
# curve between them has never been measured. It is pure analysis over prediction matrices
# both families already produce, so it costs one GPU pass and no training.
#
# Chained off mx99 with afterany rather than afterok: eighteen shards, and one that fails
# should not cost the other seventeen their analysis. The script reports how many members
# it actually found, so a short run reads as a short run rather than as a result.
#SBATCH --job-name=mix104
#SBATCH --partition=gpuq
#SBATCH --account=cshlsbs
#SBATCH --qos=slow_nice
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=12:00:00
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/mix104_%A_%a.log
#SBATCH --array=0-2%3
set -uo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
cd "$REPO"
export PYTHONPATH="$PWD:$PWD/experiments" ALBENCH_REPO="$REPO"
export MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp HP_ALLOW_UNSTAMPED=1
mkdir -p "$KOO/logs" /tmp/$USER/mpl /tmp/$USER/tmp

SIZES=(10000 30000 100000)
CELLS=(bench38_ln_e800_wd4_10k_c20 bench38_ln_e500_wd2_30k_c20 bench38_ln_e500_100k_c20)
i=$SLURM_ARRAY_TASK_ID
D=${SIZES[$i]}
MENU="$KOO/outputs/mx99/genomic_d${D}"

# The tuned-LegNet genomic cell at the same size, wherever it lives.
LEG=""
for root in "$REPO/outputs/wed41" "$KOO/outputs/mg60" "$REPO/outputs/menu_retrain_v0"; do
  if ls "$root/${CELLS[$i]}"/*.pt >/dev/null 2>&1; then LEG="$root/${CELLS[$i]}"; break; fi
done
[ -n "$LEG" ] || { echo "mix104: no LegNet cell with weights for D=$D"; exit 1; }
[ -d "$MENU/members" ] || { echo "mix104: no menu members at $MENU (mx99 incomplete)"; exit 1; }
echo "mix104: D=$D menu=$MENU legnet=$LEG"

.venv/bin/python scratchpad/nov25/mix_ratio.py \
  --menu "$MENU" --legnet "$LEG" --out "$KOO/mix_ratio_d${D}.json"
echo "mix104 d${D} done"
