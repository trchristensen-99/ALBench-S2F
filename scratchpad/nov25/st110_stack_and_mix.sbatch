#!/bin/bash
# st110: stack the mx99 menus, then measure the menu-to-LegNet mixing curve.
#
# mix104 has failed every time it has run, and the last three failures were not the bugs I
# had been fixing. mx99 trained its configurations in shards; each shard wrote its members
# and their validation predictions, and nothing ever ran the pass that fits the stack. So
# `ensemble.json` does not exist at any size and `MenuEnsemble.load` cannot open the
# directory -- the mixing curve was unreachable regardless of how the loader was called.
#
# Stacking and mixing are therefore one job here, in that order, so the ordering cannot be
# got wrong again by two jobs racing. Both steps are minutes, not hours.
#SBATCH --job-name=st110
#SBATCH --partition=gpuq
#SBATCH --account=cshlsbs
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/st110_%A_%a.log
set -euo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
cd "$REPO"
export PYTHONPATH="$PWD:$PWD/experiments" ALBENCH_REPO="$REPO"
export ALBENCH_EVAL_MULTICELL="$KOO/eval_multicell"
export MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp HP_ALLOW_UNSTAMPED=1
mkdir -p "$KOO/logs" /tmp/$USER/mpl /tmp/$USER/tmp

SIZES=(10000 30000 100000)
CFGS=(e800_wd4 e500_wd2 e500)
i=$SLURM_ARRAY_TASK_ID
D=${SIZES[$i]}
CFG=${CFGS[$i]}
MENU="$KOO/outputs/mx99/genomic_d${D}"

n=$(ls "$MENU"/members/*.pt 2>/dev/null | wc -l)
[ "$n" -ge 2 ] || { echo "st110: $MENU has $n members, nothing to stack"; exit 1; }
echo "st110: D=$D, $n menu members"

if [ ! -f "$MENU/ensemble.json" ]; then
  .venv/bin/python -m albench.cli menu stack --out "$MENU" --size "$D"
fi
[ -f "$MENU/ensemble.json" ] || { echo "st110: stack produced no ensemble.json"; exit 1; }
echo "st110: stacked D=$D"

# The tuned-LegNet side of the curve, at this size's own recipe.
LEG=$(ls -d "$REPO"/outputs/*/bench38_ln_${CFG}_*_c20 2>/dev/null | head -1)
[ -n "$LEG" ] && [ "$(ls "$LEG"/*.pt 2>/dev/null | wc -l)" -ge 1 ] || {
  echo "st110: no tuned-LegNet cell with weights for cfg=$CFG; stacked anyway, skipping the curve"
  exit 0
}
echo "st110: legnet=$LEG"
.venv/bin/python scratchpad/nov25/mix_ratio.py \
  --menu "$MENU" --legnet "$LEG" --out "$KOO/mix_ratio_d${D}.json"
echo "st110 d${D} done"
