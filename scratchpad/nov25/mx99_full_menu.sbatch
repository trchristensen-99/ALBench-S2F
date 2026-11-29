#!/bin/bash
# mx99: train the FULL configuration set at each size, so the final ensembles exist.
#
# The question was whether the architecture loop can be pushed further. The evidence says
# no, and it is already in hand rather than needing another search:
#
#   * Selection from the search barely matters. The curated 20 configurations score
#     0.780 / 0.279 (genomic test / designed), the best 20 of a genomic-only menu 0.780 /
#     0.283, all 45 candidates 0.780 / 0.282, and a RANDOM 20 of the same pool 0.776 /
#     0.278 -- all inside the 0.003 noise. The loop's value is in producing a diverse pool
#     of configurations, not in ranking them.
#   * The K-curve has flattened. Against the stack over all 30, K = 20 loses 0.000 / 0.000
#     at 100k and 0.0003 / 0.001 at 30k. Only 10k still has anything left: 0.002 / 0.005.
#
# So the lever is not more search iterations. It is training the whole set where that is
# affordable, which is exactly what the 10k row says to do and what has not been done.
# This trains every configuration at 10k, 30k and 100k on the canonical genomic pool,
# sharded so a size finishes in parallel rather than serially.
#
# These runs are also the input to the mixing question -- how many menu members against how
# many tuned-LegNet seeds -- which cannot be answered until both sets of per-member
# validation and test predictions exist on the same corpus.
#SBATCH --job-name=mx99
#SBATCH --partition=gpuq
#SBATCH --account=cshlsbs
#SBATCH --qos=slow_nice
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=2-00:00:00
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/mx99_%A_%a.log
#SBATCH --array=0-17%12
set -euo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
cd "$REPO"
export PYTHONPATH="$PWD:$PWD/experiments"
export MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp HP_ALLOW_UNSTAMPED=1
mkdir -p "$KOO/logs" "$KOO/outputs/mx99" /tmp/$USER/mpl /tmp/$USER/tmp

SIZES=(10000 30000 100000)
NSHARD=6
i=$SLURM_ARRAY_TASK_ID
D=${SIZES[$(( i / NSHARD ))]}
SH=$(( i % NSHARD ))
POOL="$REPO/outputs/grid_pools/k562_nested/genomic_d${D}.npz"
OUT="$KOO/outputs/mx99/genomic_d${D}"

[ -f "$POOL" ] || { echo "mx99: no pool $POOL"; exit 1; }
mkdir -p "$OUT"
echo "mx99: genomic D=$D shard $SH of $NSHARD -- every configuration, one seed each"

# No --k: train the whole menu. The point of this job is the full set; capping it would
# reproduce the K = 20 ensembles that already exist.
.venv/bin/python -m albench.cli menu train \
  --pool "$POOL" --out "$OUT" --size "$D" \
  --shard "$SH/$NSHARD" --patience 16

echo "mx99 d${D} shard ${SH} done"
