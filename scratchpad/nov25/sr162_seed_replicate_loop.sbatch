#!/bin/bash
# sr162: seed-replicate the loop's best ARCHITECTURES, instead of ensembling its models.
#
# The loop's models do not ensemble well. At 100k its best single is 0.9135 and an ensemble
# of five reaches only 0.9145 (+0.001), while a tuned LegNet goes from 0.9273 single to
# 0.9523 (+0.025). Adding more loop models makes it worse, not better (k=3 0.9163 against
# k=20 0.9033).
#
# The reason is what the two sets ARE. LegNet's eight members are one architecture under
# different seeds: equally good, errors decorrelated by initialisation, so averaging is pure
# gain. The loop's members are different architectures of very uneven quality, so averaging
# mixes a good model with several mediocre ones and the diversity does not pay for it.
#
# So the fix is not more search or a bigger ensemble. Take the architectures the loop found
# and give each the seed replication LegNet gets. That keeps the loop's advantage -- it finds
# architectures whose single-model peak matches or beats LegNet -- while removing the quality
# variance that ruins the average.
#SBATCH --job-name=sr162
#SBATCH --partition=gpuq
#SBATCH --account=cshlsbs
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=1-00:00:00
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/sr162_%A_%a.log
set -euo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
cd "$REPO"
export PYTHONPATH="$PWD:$PWD/experiments" ALBENCH_REPO="$REPO"
export MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp HP_ALLOW_UNSTAMPED=1
mkdir -p "$KOO/logs" "$KOO/outputs/sr162" /tmp/$USER/mpl /tmp/$USER/tmp

# Cell = (which of the top architectures) x (which seed). The architecture list is written
# once by the picker below so every seed of an architecture is genuinely the same design.
NARCH=4
i=$SLURM_ARRAY_TASK_ID
A=$(( i / 8 ))
S=$(( i % 8 ))
D="${SR_D:-100000}"
OUT="$KOO/outputs/sr162/d${D}_arch${A}_seed${S}"
mkdir -p "$OUT"
echo "sr162: architecture rank $A, seed $S, D=$D -> $OUT"

.venv/bin/python "$KOO/bin/sr162_pick_and_train.py" \
  --arch-rank "$A" --seed "$S" --D "$D" --out-dir "$OUT"
echo "sr162 done"
