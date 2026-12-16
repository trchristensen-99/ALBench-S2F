#!/bin/bash
# yl147: is glucose/glycerol really the better condition pair, at matched data volume?
#
# Across the three pairs de Boer measured, Glu/Gly has the lowest correlation (0.776 vs
# 0.880 for the Gal/Gly pair every condition experiment has used) and the largest difference
# spread, which argues for switching. Two things argue against, and both are confounds that
# a straight switch would bake in:
#
#   VOLUME       pair_GluGly has 1,013,124 rows against pair_GalGly's 3,000,000. The yl120
#                ladder runs rungs up to 6.57M, so a Glu/Gly arm cannot even reach the sizes
#                where the Gal/Gly delta was measured. Comparing them at their own maxima
#                would compare a condition pair with a training-set size.
#
#   RELIABILITY  a noisier condition correlates lower with EVERYTHING, which is
#                indistinguishable from being biologically distinct in a single pairwise r.
#                Under a null where every pair is equally similar, rel_X = r(X,Y)r(X,Z)/r(Y,Z)
#                gives Glu 0.725, Gly 0.832, Gal 0.930 -- glucose is the LEAST reliable, so
#                its lower correlation is exactly what extra noise would produce.
#
# Noise and distinctness make opposite predictions about what we care about, which is whether
# the delta is LEARNABLE. A genuinely distinct pair has more signal to learn, so its delta r
# should rise with n at least as fast as Gal/Gly's. A merely noisier pair has a lower ceiling,
# so its delta r should sit below and flatten earlier. Running both pairs over the SAME rungs
# is what separates them; the top rungs are dropped because Glu/Gly cannot reach them.
#SBATCH --job-name=yl147
#SBATCH --partition=gpuq
#SBATCH --account=cshlsbs
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=1-00:00:00
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/yl147_%A_%a.log
set -euo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
cd "$REPO"
export PYTHONPATH="$PWD:$PWD/experiments" ALBENCH_REPO="$REPO"
export MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp HP_ALLOW_UNSTAMPED=1
mkdir -p "$KOO/logs" "$KOO/outputs/yl147" /tmp/$USER/mpl /tmp/$USER/tmp

# Only rungs both pairs can fill: pair_GluGly holds 1,013,124 rows.
PAIRS=(GalGly GalGly GalGly GluGly GluGly GluGly)
SIZES=(100000 300000 1000000 100000 300000 1000000)
i=$SLURM_ARRAY_TASK_ID
P=${PAIRS[$i]}; N=${SIZES[$i]}
# pair_GalGly_full is the ladder's file; GluGly has no _full variant.
F="$KOO/yeast_deboer/pair_${P}.tsv"
[ "$P" = "GalGly" ] && [ -f "$KOO/yeast_deboer/pair_GalGly_full.tsv" ] && F="$KOO/yeast_deboer/pair_GalGly_full.tsv"
[ -f "$F" ] || { echo "yl147: no pair file $F"; exit 1; }
rows=$(wc -l < "$F")
[ "$rows" -ge "$N" ] || { echo "yl147: $P has $rows rows, cannot fill n=$N"; exit 1; }

mkdir -p "$KOO/outputs/yl147"
echo "yl147: $P ladder rung n=$N (file has $rows rows)"
# The same entry point and the same 60 epochs as yl120, so a yl147 GalGly rung is directly
# comparable with the ladder already run -- only the pair varies.
.venv/bin/python "$KOO/bin/yeast_ladder.py" \
  --pair-file "$F" --n "$N" --epochs 60 \
  --out "$KOO/outputs/yl147/${P}_n${N}.json"
echo "yl147 $P n=$N done"
