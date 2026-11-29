#!/bin/bash
# dh96: the 300k rung of the dual-head sweep, on the default QOS tier's idle H100s.
#
# The first two-cell numbers in the study. Each cell predicts K562 and HepG2 from one
# trunk and reports four things: the two per-cell Pearsons, the Pearson on the DIFFERENCE,
# and their mean. The delta is the one that decides whether a shared trunk is enough -- a
# model can score well in both cells by learning only what they share, and the per-cell
# numbers will not reveal that while the delta will.
#
# Everything except the final Linear and the loss is the single-head trainer, so these sit
# on the same axes as every existing number rather than starting a parallel universe.
#SBATCH --job-name=dh96
#SBATCH --partition=gpuq
#SBATCH --account=cshlsbs
#SBATCH --qos=default
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=12:00:00
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/dh96_%A_%a.log
#SBATCH --array=0-5%4
set -euo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
cd "$REPO"
export PYTHONPATH="$PWD:$PWD/experiments" ALBENCH_REPO="$REPO"
export ALBENCH_EVAL_MULTICELL="$KOO/eval_multicell"
export MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp HP_ALLOW_UNSTAMPED=1
mkdir -p "$KOO/logs" "$KOO/outputs/dh95" /tmp/$USER/mpl /tmp/$USER/tmp

RES=(genomic random motif_shared_core motif_ct_enriched evoaug_paper2023 mutagenesis)
SIZES=(300000)
CFGS=(e300_wd05)

i=$SLURM_ARRAY_TASK_ID
r=${RES[$(( i % 6 ))]}
k=$(( i / 6 ))
D=${SIZES[$k]}; CFG=${CFGS[$k]}

# The multicell pools mc65 wrote: whichever size that reservoir was labelled at. The
# trainer slices its own prefix, so one file serves every rung.
POOL=$(ls "$KOO"/pools_multicell/${r}_d*.multicell.npz 2>/dev/null | head -1)
[ -n "$POOL" ] || { echo "dh96: no multicell pool for $r"; exit 1; }
ls "$KOO"/eval_multicell/*val*.multicell.npz >/dev/null 2>&1 || { echo "HepG2 validation labels missing; run mc94"; exit 1; }
echo "dh96: $r D=$D cfg=$CFG pool=$(basename "$POOL")"

.venv/bin/python scratchpad/nov25/bench33_dual.py \
  --D "$D" --cfg "$CFG" --pool "$POOL" \
  --seeds 0=95236470,1=95236471,2=95236472 --save-weights \
  --out-root "$KOO/outputs/dh95/${r}_d${D}"
echo "dh96 $r d$D done"
