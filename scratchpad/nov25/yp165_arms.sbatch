#!/bin/bash
# yp165 step 2: the arms that choose the yeast condition pair.
#
# The decision is which PAIR of conditions the main study carries, and the thing being chosen
# for is the between-condition DIFFERENCE, not either level. So every arm is scored on the
# contrast, and the deciding number is r_diff^2 * var(diff) -- the absolute contrast variance
# recovered. A normalised metric picks the pair whose differences are smallest: Gal/Gly has
# the best r_diff of the three de Boer pairs (0.325) and recovers less absolute signal than
# Glu/Gly (0.451 against 0.636), because its differences are smaller. Absolute is what the
# downstream design problem spends its oligos on.
#
# Three arms per pair:
#   mt   one model, a head per condition (plus a difference head where the data is paired)
#   st   one model per condition, differenced afterwards
#   mtw  mt with the targets standardised before the loss
#
# mtw is not a tuning variant, it is a fix for a measured bug. In outputs/yl151 the contrast
# has a POSITIVE r and a NEGATIVE variance explained on every pair -- ranked right, scaled
# wrong. An MSE averaged over the outputs is dominated by the largest-spread output, and
# var(level) ~ 18 against var(diff) ~ 4-8, so the difference head barely moves off its
# initialisation. r^2 bounds what recalibration alone could fix, so the run is only evidence
# that the weighting changed the LEARNING if it clears that bound; the script records the gap.
#
# Vaishnav appears twice. The brief says its two training sets share no sequence, so only
# separate models differenced afterwards are possible; the prep step measured that instead of
# assuming it, and it is false -- the two files have millions of sequences in common. So
# `vpair` is the honest pair (b): the exact join, with real paired labels, scored the same
# way as de Boer. `vaishnav` keeps the brief's disjoint reading as the control, with the two
# single-task models and a masked-head multi-task model trained on rows that each supervise
# only one head. Keeping both says how much the premise cost.
#
# Seeds 1-3 per cell: a single run of this family has sd ~0.008 on r, which is the size of
# the gaps being read here.
#SBATCH --job-name=yp165
#SBATCH --partition=gpuq
#SBATCH --account=cshlsbs
#SBATCH --qos=slow_nice
#SBATCH --gres=gpu:1
#SBATCH --constraint=h100
#SBATCH --exclude=bamgpu23
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=2-00:00:00
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/yp165_%A_%a.log
set -euo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
cd "$REPO"
export PYTHONPATH="$PWD:$PWD/experiments" MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp
mkdir -p "$KOO/logs" "$KOO/outputs/yp165" /tmp/$USER/mpl /tmp/$USER/tmp

#    0-8    de Boer Glu/Gly, paired                     mt / st / mtw
#    9-17   Vaishnav complex/defined, joined on sequence mt / st / mtw
#   18-23   Vaishnav complex/defined, disjoint samples   st / mt (masked heads)
PAIRS=(deboer deboer deboer deboer deboer deboer deboer deboer deboer \
       vpair  vpair  vpair  vpair  vpair  vpair  vpair  vpair  vpair  \
       vaishnav vaishnav vaishnav vaishnav vaishnav vaishnav)
ARMS=( mt     mt     mt     st     st     st     mtw    mtw    mtw    \
       mt     mt     mt     st     st     st     mtw    mtw    mtw    \
       st       st       st       mt       mt       mt)
SEEDS=(1      2      3      1      2      3      1      2      3      \
       1      2      3      1      2      3      1      2      3      \
       1        2        3        1        2        3)

i=${SLURM_ARRAY_TASK_ID:?set --array}
P=${PAIRS[$i]}; A=${ARMS[$i]}; S=${SEEDS[$i]}
EPOCHS=${YP165_EPOCHS:-30}
NTRAIN=${YP165_NTRAIN:-300000}
TAG=${YP165_TAG:-}

case "$P" in
  deboer)   DATA="$KOO/pools/yp165/deboer_GluGly.npz" ;;
  vpair)    DATA="$KOO/pools/yp165/vaishnav_paired.npz" ;;
  vaishnav) DATA="$KOO/pools/yp165/vaishnav_ComplexDefined.npz" ;;
esac
[ -f "$DATA" ] || { echo "yp165: missing $DATA -- run yp165_prep.sbatch first"; exit 1; }

# A guard may only fail the job when it can PROVE the configuration wrong. Each check below
# either finds its field and judges it, or says it could not look and lets the job run.
.venv/bin/python - "$DATA" "$P" <<'PY'
import sys
import numpy as np
z = np.load(sys.argv[1])
pair = sys.argv[2]
need = (["train_seq", "train_a", "train_b", "test_seq", "test_a", "test_b"]
        if pair in ("deboer", "vpair")
        else ["a_train_seq", "a_train_y", "b_train_seq", "b_train_y", "nat_seq", "rnd_seq"])
missing = [k for k in need if k not in z.files]
if missing:
    print(f"yp165 guard: {sys.argv[1]} lacks {missing}; the prep step did not finish")
    sys.exit(1)
if "width" in z.files:
    w = int(z["width"])
    if w < 80 or w > 400:
        print(f"yp165 guard: width {w} is not a plausible yeast promoter length")
        sys.exit(1)
else:
    print("yp165 guard: no width field; not judging it")
print("yp165 guard: ok " + " ".join(f"{k}={z[k].shape}" for k in need if z[k].ndim))
PY

OUT="$KOO/outputs/yp165/${TAG}${P}_${A}_s${S}.json"
echo "yp165[$i]: $P / $A / seed $S -> $OUT (epochs=$EPOCHS n=$NTRAIN)"
.venv/bin/python "$KOO/bin/yp165_train.py" \
  --data "$DATA" --pair "$P" --arm "$A" --seed "$S" \
  --n-train "$NTRAIN" --epochs "$EPOCHS" --out "$OUT"
echo "yp165[$i] done"
