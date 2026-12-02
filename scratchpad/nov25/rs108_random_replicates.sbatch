#!/bin/bash
# rs108: measure the sd of RANDOM selection, which has never actually been measured.
#
# The three "random pilots" at 540k report +-0.0001, and that number has been used as the
# noise floor every comparison is judged against. It is not a noise floor. All three drew
# the SAME 30,000 rows -- measured overlap 1.0000, because random never touches the pilot
# bank and the selection seed was fixed at 0 for all three -- so +-0.0001 is the scatter of
# three training seeds on one fixed dataset. The variability of random selection itself,
# which is what "uncertainty beats random by N sigma" divides by, is unknown.
#
# Five independent draws, five different selection seeds, same pool and same bank-free rule.
# The spread this produces is the honest denominator. It is also the cheapest experiment on
# the board: no bank, no uncertainty, five 60k trainings.
#
# If it comes back near 0.0001, nothing changes and the claim is as strong as stated. If it
# comes back near the 0.0017 seen for bank-driven rules, every "sigma" quoted against random
# needs restating -- which is worth knowing before the ranking goes in a registered report.
#SBATCH --job-name=rs108
#SBATCH --partition=gpuq
#SBATCH --account=cshlsbs
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/rs108_%A_%a.log
set -euo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
cd "$REPO"
export PYTHONPATH="$PWD:$PWD/experiments"
export MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp HP_ALLOW_UNSTAMPED=1
mkdir -p "$KOO/logs" "$KOO/outputs/rs108" /tmp/$USER/mpl /tmp/$USER/tmp

# Both starts are affected -- the 300k random pilots overlap 1.0000 too -- so the same
# script serves both, selected by RS_START at submit time rather than by a second copy.
case "${RS_START:-30k}" in
  30k)  POOL="$KOO/pools/u6_540000.npz";       SEED=30000;  STEP=30000;  N=60000;  CFG=e500_wd2; CAP=540000
        BANK="$REPO/outputs/wed41/bench38_ln_e500_wd2_30k_c20" ;;
  300k) POOL="$KOO/pools/g300_u6_1800000.npz"; SEED=300000; STEP=150000; N=450000; CFG=e300_wd05; CAP=1800000
        BANK="$KOO/outputs/pb89/pilotA/bench38_ln_e300_wd05_300k_c20" ;;
  *) echo "rs108: unknown RS_START=${RS_START}"; exit 1 ;;
esac
# run_al requires --bank even for `random`, which never reads it. Passing this start's own
# canonical bank keeps the call honest: the draw is uniform and the bank is not consulted,
# so WHICH bank it is cannot affect the result -- but it has to exist, and omitting it
# killed every cell of this arm in three seconds.
[ -d "$BANK" ] || { echo "rs108: bank $BANK missing"; exit 1; }
i=$SLURM_ARRAY_TASK_ID
SEL_SEED=$(( 500 + i ))
# Independent training seeds too, so the spread is draw + training, matching how the
# bank-driven pilots were measured. Comparing a draw-only sd against a draw+training sd
# would understate random again, in the other direction.
TRAIN="0=$(( 108000000 + i * 10 + 1 )),1=$(( 108000000 + i * 10 + 2 )),2=$(( 108000000 + i * 10 + 3 ))"
TAG="${RS_START:-30k}_randomdraw_s${SEL_SEED}"

[ -f "$POOL" ] || { echo "rs108: candidate pool missing: $POOL"; exit 1; }
echo "rs108 $TAG: independent random draw, selection seed $SEL_SEED"

NEXT="$KOO/pools/sel_${TAG}_d${N}.npz"
if [ ! -f "$NEXT" ]; then
  .venv/bin/python -m albench.acquisition.run_al \
    --pool "$POOL" --seed-size "$SEED" --cap "$CAP" --bank "$BANK" \
    --method random --select "$STEP" --seed "$SEL_SEED" --out "$NEXT"
fi

if [ -d "$KOO/outputs/rs108/${TAG}" ] && [ "$(ls "$KOO/outputs/rs108/${TAG}"/*/*.pt 2>/dev/null | wc -l)" -ge 3 ]; then
  echo "rs108 $TAG already trained; skipping"
else
  .venv/bin/python scripts/program_oct22/bench33_legnet.py \
    --D "$N" --cfg "$CFG" --seeds "$TRAIN" \
    --ctx 20 --save-weights --pool "$NEXT" --out-root "$KOO/outputs/rs108/${TAG}"
fi
echo "rs108 $TAG done"
