#!/bin/bash
# dv91: how each reservoir's own diversity behaves as its corpus grows.
#
# Everything measured so far compares what a RULE took against what it was offered. That
# says nothing about the reservoirs themselves, and the reservoir question is the one a 4M
# order actually turns on: a generator whose effective motif count is flat in D is
# repeating itself, and buying more of it buys nothing however good it looks at 30k.
#
# Six reservoirs at every nested size they reach (10k / 30k / 100k / 300k, and 1M for the
# two motif ones), profiled on the same axes as the acquisition analysis -- motif identity
# and count, effective motif count, 6-mer entropy, nearest-neighbour redundancy, GC, CpG,
# and the activity distribution. Because the metrics are shared, a reservoir's curve and a
# rule's selection can be read on one plot.
#
# Cheap enough to be worth doing properly: the scan is a matmul and the encoder is
# vectorised, so the full sweep is minutes rather than the half-hour the first version took.
#SBATCH --job-name=dv91
#SBATCH --partition=gpuq
#SBATCH --account=cshlsbs
#SBATCH --qos=slow_nice
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=08:00:00
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/dv91_%A_%a.log
#SBATCH --array=0-3%4
set -euo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
cd "$REPO"
export PYTHONPATH="$PWD:$PWD/experiments" ALBENCH_REPO="$REPO"
export MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp HP_ALLOW_UNSTAMPED=1
mkdir -p "$KOO/logs" /tmp/$USER/mpl /tmp/$USER/tmp

RES="genomic,random,motif_shared_core,motif_ct_enriched,evoaug_paper2023,mutagenesis"

.venv/bin/python "$KOO/bin/diversity_analysis.py" \
  --out "$KOO/diversity_sizes_shard${SLURM_ARRAY_TASK_ID}.json" \
  --reservoir-sizes "$RES" \
  --selections "$KOO/pools/sel_*.npz" \
  --shard "$SLURM_ARRAY_TASK_ID" --nshards 4
echo "dv91 shard ${SLURM_ARRAY_TASK_ID} done"
