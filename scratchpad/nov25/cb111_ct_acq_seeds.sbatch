#!/bin/bash
# cb111: put error bars on ca107, which is currently one seed per arm.
#
# ca107 ranks the acquisition heads on r_delta at the 300k start as diff 0.9139 > k562
# 0.9122 > mean 0.9117 > random 0.9060. The ordering is sensible and every head beats
# random, but the gap between diff and k562 is 0.0022 and the arm has ONE training seed, so
# that gap is not distinguishable from seed noise. Reporting a 0.0022 win as a win is the
# mistake this whole week has been about.
#
# At the 30k start the same contrast was +0.0086 (da103), so the live question is whether
# targeting the difference stops paying as the corpus grows -- which is a real finding if
# true, and needs more than one seed either way.
#
# Training only: ca107's selections and their HepG2 labels already exist, so this re-trains
# the SAME four corpora under new seeds and nothing about the data changes. Two extra seeds
# per arm takes each to n=3, matching how every other arm in the study is replicated.
#SBATCH --job-name=cb111
#SBATCH --partition=gpuq
#SBATCH --account=cshlsbs
#SBATCH --cpus-per-task=8
#SBATCH --mem=240G
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/cb111_%A_%a.log
set -euo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
cd "$REPO"
export PYTHONPATH="$PWD:$PWD/experiments" ALBENCH_REPO="$REPO"
export ALBENCH_EVAL_MULTICELL="$KOO/eval_multicell"
export MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp HP_ALLOW_UNSTAMPED=1
mkdir -p "$KOO/logs" "$KOO/outputs/ca107" /tmp/$USER/mpl /tmp/$USER/tmp

HEADS=(diff mean k562 random)
N=450000; CFG=e300_wd05
i=$SLURM_ARRAY_TASK_ID
H=${HEADS[$(( i % 4 ))]}
S=$(( i / 4 ))            # 0 -> seed index 1, 1 -> seed index 2 (index 0 is ca107's own)
TAG="g300_u6_1800k_ct_${H}"
SEEDIDX=$(( S + 1 ))
TRAIN="${SEEDIDX}=$(( 111000000 + SEEDIDX * 100 + i ))"

DUAL="$KOO/pools/dual_${TAG}_d${N}.npz"
[ -f "$DUAL" ] || { echo "cb111: $DUAL missing -- ca107 must have written it"; exit 1; }
# Same corpus, new seed. Writing into ca107's own out-root is deliberate: the seeds belong
# to the same cell, and the scorer averages r*_dual_*.npz across whatever is there.
echo "cb111 $TAG: seed index $SEEDIDX on the existing two-cell corpus"
.venv/bin/python scratchpad/nov25/bench33_dual.py \
  --D "$N" --cfg "$CFG" --pool "$DUAL" --heads-mode plus_diff \
  --seeds "$TRAIN" --save-weights --out-root "$KOO/outputs/ca107/${TAG}"
echo "cb111 $TAG seed $SEEDIDX done"
