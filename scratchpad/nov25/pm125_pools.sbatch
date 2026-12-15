#!/bin/bash
# Stage B pool construction, on CPU.
#
# Same reasoning as Stage A's: this is a load, a mask and a write over a 10M-row archive, and
# doing it inside a grid cell holds an H100 idle while it runs. cpu_snice is a separate job
# counter from slow_nice's 40, so these cost the GPU grid nothing.
#
# One pool per DISTINCT (sources, weights, size, replicate); the rule block shares a pool
# across five rules, and building it per cell would repeat the work five times concurrently
# and race on the output path.
#SBATCH --job-name=pm125p
#SBATCH --partition=cpuq
#SBATCH --account=cshlsbs
#SBATCH --qos=cpu_snice
#SBATCH --cpus-per-task=4
#SBATCH --mem=160G   # measured: loads the full 10M pool
#SBATCH --time=08:00:00
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/pm125p_%A_%a.log
set -euo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
cd "$REPO"
export PYTHONPATH="$PWD:$PWD/experiments" TMPDIR=/tmp/$USER/tmp
mkdir -p "$KOO/pools" /tmp/$USER/tmp

LINE=$(sed -n "$(( SLURM_ARRAY_TASK_ID + 1 ))p" "$KOO/bin/stageB_manifest_pools.tsv")
[ -n "$LINE" ] || { echo "pm125p: no row $SLURM_ARRAY_TASK_ID"; exit 1; }
IFS=$'\t' read -r SRC WEIGHTS SZ REP <<<"$LINE"
# The manifest writes "-" for an absent value: tab is IFS whitespace, so a genuinely empty
# column would collapse and shift every later one left.
[ "$WEIGHTS" = "-" ] && WEIGHTS=""
[ -n "$REP" ] && [ -n "$SZ" ] && [ -n "$SRC" ] || {
  echo "pm125p: malformed manifest row $SLURM_ARRAY_TASK_ID: $LINE"; exit 1; }
[ -f "$KOO/pools/big10M_rep${REP}.npz" ] || {
  echo "pm125p: no pool big10M_rep${REP}.npz for replicate '${REP}'"; exit 1; }

WKEY=$(echo "${WEIGHTS:-equal}" | tr ',' '-')
POOL="$KOO/pools/pm125_$(echo "$SRC" | md5sum | cut -c1-8)_${WKEY}_${SZ}_s${PM_SEEDN:-30000}_rep${REP}.npz"
if [ -f "$POOL" ]; then echo "pm125p: $POOL already built"; exit 0; fi

# PM_SEEDN must match what the grid cells pass, or the pool carries a shorter labelled
# prefix than they ask for and every cell fails on rows the builder left as NaN.
.venv/bin/python "$KOO/bin/build_mix_pool.py" --big "$KOO/pools/big10M_rep${REP}.npz" \
  --seed-n "${PM_SEEDN:-30000}" --size "$SZ" --sources "$SRC" ${WEIGHTS:+--weights "$WEIGHTS"} --out "$POOL"
echo "pm125p done: $POOL"
