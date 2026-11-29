#!/bin/bash
# br97: the 100k rung for every reservoir that has a pool, not just the six on the figures.
#
# The deliverable is an UNBIASED recommendation, and the current scaling figures carry six
# reservoirs because those are the six that happened to get trained at every size. Arm A
# ran nineteen at 30k; mg60 added 10k and 100k for six of them. So thirteen reservoirs are
# represented at one size and are invisible on every curve -- which is a selection effect,
# not a finding, and exactly the kind of thing a registered report should not inherit.
#
# This fills 100k for whatever has a pool and no cell yet. 100k rather than 10k because it
# is the rung that distinguishes reservoirs: at 10k almost everything is data-starved and
# the curves bunch, while by 100k the orderings have separated.
#
# Cells that already exist are skipped, so this is safe to resubmit and cannot overwrite
# an existing arm with a thinner one.
#SBATCH --job-name=br97
#SBATCH --partition=gpuq
#SBATCH --account=cshlsbs
#SBATCH --qos=slow_nice
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=1-00:00:00
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/br97_%A_%a.log
#SBATCH --array=0-19%10
set -euo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
cd "$REPO"
export PYTHONPATH="$PWD:$PWD/experiments"
export MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp HP_ALLOW_UNSTAMPED=1
mkdir -p "$KOO/logs" "$KOO/outputs/br97" /tmp/$USER/mpl /tmp/$USER/tmp
NEST="$REPO/outputs/grid_pools/k562_nested"

# Every reservoir with a 100k pool, in a fixed order so a task index always means the same
# reservoir across resubmissions.
mapfile -t POOLS < <(ls "$NEST"/*_d100000.npz 2>/dev/null | grep -vE 'contaminated|bak_|zoonomia_hx|_sliced_' | sort)
P=${POOLS[$SLURM_ARRAY_TASK_ID]:-}
[ -n "$P" ] || { echo "br97: no pool at index $SLURM_ARRAY_TASK_ID (have ${#POOLS[@]})"; exit 0; }
r=$(basename "$P" _d100000.npz)

# Skip anything the study already has at this size, in either output root, so a rerun adds
# only what is missing.
for root in "$REPO/outputs/wed41" "$REPO/outputs/menu_retrain_v0" "$KOO/outputs/mg60"; do
  d="$root/bench38_ln_e500_100k_c20_${r}"
  [ "$r" = "genomic" ] && d="$root/bench38_ln_e500_100k_c20"
  if ls "$d"/*_meta.json >/dev/null 2>&1; then echo "br97: $r already has a 100k cell at $d"; exit 0; fi
done

# Some pools are named for a size they do not reach: one *_d100000.npz holds 60,689 rows.
# bench33 asserts on that, so check here and record it as a capacity limit instead of a
# crash -- a reservoir that cannot fill the rung is a finding, not an error.
n=$(.venv/bin/python -c "import numpy as np,sys; print(len(np.load(sys.argv[1],allow_pickle=True)['sequences']))" "$P")
if [ "$n" -lt 100000 ]; then echo "SKIP $r: pool holds $n rows, short of 100000 -- capacity-limited"; exit 0; fi

echo "br97: $r at 100k (tuned 100k recipe)"
ARGS=(--D 100000 --cfg e500 --seeds 0=97236470,1=97236471,2=97236472
      --ctx 20 --save-weights --out-root "$KOO/outputs/br97")
# genomic is the trainer's default corpus and is named without a suffix; passing --pool for
# it would stamp a different cell name and split the curve.
if [ "$r" != "genomic" ]; then ARGS+=(--pool "$P"); fi

.venv/bin/python scripts/program_oct22/bench33_legnet.py "${ARGS[@]}"
echo "br97 $r done"
