#!/bin/bash
# Write $K/w300/w300_cells.tsv -- one line per cell, carrying the EXACT sbatch arguments that
# would recreate that one array task.
#
# WHY A MANIFEST AND NOT A COPY OF THE LAUNCH SCRIPT. The sweeper has to resubmit ONE dead cell,
# not a whole array: re-running `--array=1-3` because task 2 died would restart the two healthy
# cells as well. The fields below are the same values w300_launch.sh submitted, written out per
# task so a resubmission is `sbatch --array=<that task> <those args>` and nothing else.
#
# The cell NAME must match what the sbatch scripts construct, because the sweeper looks for
# $K/outputs/<wave>/<cell>/COMPLETE:
#   yeast: "${W_TAG}_r${SLURM_ARRAY_TASK_ID}"
#   human: "w320_${W_CORPUS}_d${W_D}_r${SLURM_ARRAY_TASK_ID}"
# A mismatch here would make the sweeper think every cell is dead and resubmit all twelve, so
# the generator derives both from the same variables rather than spelling them twice.
set -uo pipefail
K=/grid/koo/home/christen/nov25_extra
W=$K/w300
POOLS=$K/pools_multicell
CTX=$K/bin
OUT=$W/w300_cells.tsv

Y=$W/w300_yeast_size.sbatch
H=$W/w300_human_capacity.sbatch

{
printf '# cell\twave\tarray\tsbatch args (resubmit as: sbatch --array=<array> <args>)\n'

# ---- w310, yeast, AXIS: training size -------------------------------------------------
for r in 1 2 3; do
  printf 'w310_d100k_h100_r%s\tw310\t%s\t--account=koolab --qos=bio_ai --time=20:00:00 --gres=gpu:1 --constraint=h100 --export=ALL,W_D=100000,W_CAP=60,W_BUDGET=12.0,W_ROUNDS=5,W_PERROUND=4,W_GPUCLASS=h100,W_TAG=w310_d100k_h100 %s\n' "$r" "$r" "$Y"
done
for r in 1 2; do
  printf 'w310_d100k_v100_r%s\tw310\t%s\t--account=cshlsbs --qos=slow_nice --time=40:00:00 --gres=gpu:1 --constraint=v100 --export=ALL,W_D=100000,W_CAP=240,W_BUDGET=24.0,W_ROUNDS=5,W_PERROUND=4,W_GPUCLASS=v100,W_TAG=w310_d100k_v100 %s\n' "$r" "$r" "$Y"
done
for r in 1 2; do
  printf 'w310_d30k_h100_r%s\tw310\t%s\t--account=cshlsbs --qos=default --time=11:30:00 --gres=gpu:1 --constraint=h100 --export=ALL,W_D=30000,W_CAP=20,W_BUDGET=5.0,W_ROUNDS=5,W_PERROUND=4,W_GPUCLASS=h100,W_TAG=w310_d30k_h100 %s\n' "$r" "$r" "$Y"
done

# ---- w320, human, AXES: time budget (genomic) and corpus (random, mutagenesis) ---------
for r in 1 2 3; do
  printf 'w320_genomic_d300000_r%s\tw320\t%s\t--account=koolab --qos=bio_ai --time=46:00:00 --gres=gpu:1 --constraint=h100 --export=ALL,W_D=300000,W_POOL=%s/genomic_d300000.multicell.npz,W_CTX=%s/ar195_ctx_cp_genomic_300000.txt,W_CORPUS=genomic,W_BASECAP=170,W_BUDGET=36.0,W_ROUNDS=4,W_PERROUND=3,W_GPUCLASS=h100,W_AXIS=time_budget %s\n' "$r" "$r" "$POOLS" "$CTX" "$H"
done
for c in random mutagenesis; do
  printf 'w320_%s_d300000_r1\tw320\t1\t--account=cshlsbs --qos=slow_nice --time=72:00:00 --gres=gpu:1 --constraint=h100 --export=ALL,W_D=300000,W_POOL=%s/%s_d300000.multicell.npz,W_CTX=%s/ar195_ctx_cp_%s_300000.txt,W_CORPUS=%s,W_BASECAP=170,W_BUDGET=36.0,W_ROUNDS=4,W_PERROUND=3,W_GPUCLASS=h100,W_AXIS=corpus %s\n' "$c" "$POOLS" "$c" "$CTX" "$c" "$c" "$H"
done
} > "$OUT"

echo "wrote $OUT ($(grep -cvE '^#|^$' "$OUT") cells)"
# Prove the names the sweeper will look for actually exist (or are legitimately not created
# yet). A silent name mismatch would make the sweeper resubmit all twelve cells.
echo "=== name check against live output dirs ==="
miss=0
while IFS=$'\t' read -r cell wave arr args; do
  case "$cell" in ''|'#'*) continue;; esac
  if [ -d "$K/outputs/$wave/$cell" ]; then echo "  present  $wave/$cell"; else echo "  pending  $wave/$cell"; miss=$((miss+1)); fi
done < "$OUT"
echo "  ($miss of $(grep -cvE '^#|^$' "$OUT") have no directory yet -- expected for cells still queued)"
