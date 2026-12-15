#!/bin/bash
# pm124 pool construction, moved off the GPU.
#
# Building a composition pool is a load of a 10M-row archive, a boolean mask per source and a
# write -- no arithmetic a GPU helps with. Done inside the grid cell it holds an H100 idle for
# minutes before training starts, and it is repeated by every cell that shares a pool. Here it
# runs once per pool on cpuq under cpu_snice, whose job limit is an entirely separate counter
# from slow_nice's 40, so it costs nothing that the GPU grid wants.
#
# The grid cells already skip this step when the pool exists, so they simply find their pool
# ready. Nothing about the cells needs to change.
#
# Throttled rather than fully parallel: every task reads the same multi-gigabyte pool, and 21
# concurrent readers punish the filesystem more than they gain.
#SBATCH --job-name=pm124p
#SBATCH --partition=cpuq
#SBATCH --account=cshlsbs
#SBATCH --qos=cpu_snice
#SBATCH --cpus-per-task=4
#SBATCH --mem=160G   # measured: loads the full 10M pool
#SBATCH --time=06:00:00
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/pm124p_%A_%a.log
set -euo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
cd "$REPO"
export PYTHONPATH="$PWD:$PWD/experiments" TMPDIR=/tmp/$USER/tmp
mkdir -p "$KOO/pools" /tmp/$USER/tmp

NAMES=(random motif_shared_core motif_ct_enriched evoaug_paper2023 mutagenesis zoonomia_orthologs union6)
ALL6=random,motif_shared_core,motif_ct_enriched,evoaug_paper2023,mutagenesis,zoonomia_orthologs
SIZES=(100000 300000 1000000)

i=$SLURM_ARRAY_TASK_ID
NAME=${NAMES[$(( i / 3 ))]}
SZ=${SIZES[$(( i % 3 ))]}
if [ "$NAME" = "union6" ]; then SRC=$ALL6; else SRC=$NAME; fi

POOL="$KOO/pools/pm124_${NAME}_${SZ}.npz"
if [ -f "$POOL" ]; then echo "pm124p: $POOL already built"; exit 0; fi

.venv/bin/python "$KOO/bin/build_mix_pool.py" --big "$KOO/pools/big10M_rep1.npz" \
  --seed-n 30000 --size "$SZ" --sources "$SRC" --out "$POOL"
echo "pm124p ${NAME}_${SZ} done"
