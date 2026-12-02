#!/bin/bash
# pd105: does the auxiliary-difference head help on EVERY corpus, or only on genomic?
#
# hs102 measured the head structure on one corpus (genomic, 30k) and found something worth
# generalising: training with the K562-HepG2 difference as a third output lifts r_delta from
# 0.730-0.741 to 0.766-0.770 while leaving both per-cell numbers untouched, and a `split`
# head -- a whole separate head per cell -- buys nothing at all. The gain survives reading
# the SHARED outputs rather than the dedicated one (r_delta 0.7677 vs r_delta_head 0.7676),
# so it comes from training against the difference, not from having an output for it.
#
# That is a recipe change, and a recipe change measured on one corpus is a recipe change
# measured on one corpus. The cell-type endpoints now say the difference is where corpora
# actually separate -- the genomic-vs-random gap is 0.077 on the delta against 0.030 on
# HepG2 alone -- so if plus_diff interacts with the corpus, every cell-type ranking we are
# about to recommend is measured on the wrong student.
#
# This repeats dh95 exactly -- same reservoirs, sizes, recipes, pools and training seeds --
# changing only --heads-mode. Paired against dh95 cell by cell, the difference IS the effect.
#SBATCH --job-name=pd105
#SBATCH --partition=gpuq
#SBATCH --account=cshlsbs
#SBATCH --qos=slow_nice
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=1-00:00:00
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/pd105_%A_%a.log
#SBATCH --array=0-11%6
set -euo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
cd "$REPO"
export PYTHONPATH="$PWD:$PWD/experiments" ALBENCH_REPO="$REPO"
export ALBENCH_EVAL_MULTICELL="$KOO/eval_multicell"
export MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp HP_ALLOW_UNSTAMPED=1
mkdir -p "$KOO/logs" "$KOO/outputs/pd105" /tmp/$USER/mpl /tmp/$USER/tmp

RES=(genomic random motif_shared_core motif_ct_enriched evoaug_paper2023 mutagenesis)
SIZES=(30000 100000)
CFGS=(e500_wd2 e500)

i=$SLURM_ARRAY_TASK_ID
r=${RES[$(( i % 6 ))]}
k=$(( i / 6 ))
D=${SIZES[$k]}; CFG=${CFGS[$k]}

POOL=$(ls "$KOO"/pools_multicell/${r}_d*.multicell.npz 2>/dev/null | head -1)
[ -n "$POOL" ] || { echo "pd105: no multicell pool for $r"; exit 1; }
ls "$KOO"/eval_multicell/*val*.multicell.npz >/dev/null 2>&1 || { echo "HepG2 validation labels missing; run mc94"; exit 1; }
# Refuse rather than silently train an unpaired cell: the whole value of this arm is that
# it differs from dh95 in one argument, so a missing dh95 partner makes the cell unreadable.
[ -d "$KOO/outputs/dh95/${r}_d${D}" ] || { echo "pd105: no dh95 partner for ${r}_d${D}; nothing to pair against"; exit 1; }
echo "pd105: $r D=$D cfg=$CFG heads=plus_diff (dh95 partner exists)"

.venv/bin/python scratchpad/nov25/bench33_dual.py \
  --D "$D" --cfg "$CFG" --pool "$POOL" --heads-mode plus_diff \
  --seeds 0=95236470,1=95236471,2=95236472 --save-weights \
  --out-root "$KOO/outputs/pd105/${r}_d${D}"
echo "pd105 $r d$D done"
