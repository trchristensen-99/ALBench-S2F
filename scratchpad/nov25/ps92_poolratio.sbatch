#!/bin/bash
# ps92: should the candidate pool be a fixed SIZE, or a fixed MULTIPLE of the corpus?
#
# The open question is whether one pool size serves every setting or whether it has to
# scale with the corpus. What we have so far cannot answer it, because the two starts were
# run at unmatched ratios: 30k chose from 60k/180k/540k/1.5M (2x/6x/18x/50x its own size)
# and 300k chose from 200k/700k/1.5M (0.7x/2.3x/5x). A saturation point measured in
# absolute rows and one measured in multiples look identical on three points and imply
# completely different recommendations at 4M.
#
# This fills the matched ratios. At the 300k start the six-reservoir union caps near 1.8M
# (four of the six hold 300,000 sequences), so 6x is the largest multiple reachable there
# -- and 6x is also a rung the 30k start already has at 180k. With 2x and 6x measured at
# both starts, "same absolute size" and "same multiple" finally make different predictions
# that the data can separate.
#
# Three pilots per point, because the saturation these arms are meant to locate is a
# difference of ~0.006 in MSE and the pilot spread at this start is ~0.0003.
#SBATCH --job-name=ps92
#SBATCH --partition=gpuq
#SBATCH --account=cshlsbs
#SBATCH --qos=slow_nice
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=240G
#SBATCH --time=2-00:00:00
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/ps92_%A_%a.log
#SBATCH --array=0-5%6
set -euo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
cd "$REPO"
export PYTHONPATH="$PWD:$PWD/experiments" ALBENCH_REPO="$REPO"
export MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp HP_ALLOW_UNSTAMPED=1
mkdir -p "$KOO/logs" "$KOO/outputs/ps92" "$KOO/pools" /tmp/$USER/mpl /tmp/$USER/tmp

SIX="random:1 motif_shared_core:1 motif_ct_enriched:1 evoaug_paper2023:1 mutagenesis:1 zoonomia_orthologs:1"
# 2x and 6x the 300,000-row seed, matching the 60k and 180k rungs at the 30k start.
SIZES=(600000 1800000)
PILOTS=(A B C)
TRAIN_A="0=92100001,1=92100002,2=92100003"
TRAIN_B="0=92200001,1=92200002,2=92200003"
TRAIN_C="0=92300001,1=92300002,2=92300003"
SEED=300000; STEP=150000; N=450000

i=$SLURM_ARRAY_TASK_ID
SZ=${SIZES[$(( i % 2 ))]}
P=${PILOTS[$(( i / 2 ))]}
case $P in
  A) TRAIN=$TRAIN_A ;;
  B) TRAIN=$TRAIN_B ;;
  C) TRAIN=$TRAIN_C ;;
esac
POOL="$KOO/pools/g300_u6_${SZ}.npz"
BANK="$KOO/outputs/pb89/pilot${P}/bench38_ln_e300_wd05_300k_c20"
TAG="g300_u6_${SZ}_epistemic_pilot${P}"

if [ ! -f "$POOL" ]; then
  .venv/bin/python "$KOO/bin/build_pool_mix.py" --seed-res genomic --seed-n "$SEED" \
      --members $SIX --cand-n "$SZ" --out "$POOL"
fi
n_pt=$(ls "$BANK"/*.pt 2>/dev/null | wc -l)
[ "$n_pt" -ge 3 ] || { echo "ps92: pilot bank $BANK has $n_pt members, need >=3"; exit 1; }
echo "ps92 $TAG: candidates=$SZ ($(( SZ / SEED ))x the seed) pilot=$P"

NEXT="$KOO/pools/sel_${TAG}_d${N}.npz"
if [ ! -f "$NEXT" ]; then
  .venv/bin/python -m albench.acquisition.run_al \
    --pool "$POOL" --seed-size "$SEED" --cap "$SZ" \
    --bank "$BANK" --method epistemic --select "$STEP" --seed 0 --out "$NEXT"
fi

.venv/bin/python scripts/program_oct22/bench33_legnet.py \
  --D "$N" --cfg e300_wd05 --seeds "$TRAIN" \
  --ctx 20 --save-weights --pool "$NEXT" --out-root "$KOO/outputs/ps92/${TAG}"
echo "ps92 $TAG done"
