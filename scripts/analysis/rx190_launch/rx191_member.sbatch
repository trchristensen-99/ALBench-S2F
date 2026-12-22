#!/bin/bash
# One ensemble member, one corpus. The member set is IDENTICAL across every cell: varying it
# would confound what the ensemble is made of with what the corpus contains, which is the
# comparison the whole grid exists to make.
#
# arch-C290 is deliberately absent. It costs 7-9 h per run against arch-C260's 3-4 h for the
# same job, and at 3 heads on the base cx182 measured it slightly BEHIND C260 on all three
# cells, so it buys queue risk rather than accuracy.
#SBATCH --job-name=rx191m
#SBATCH --partition=gpuq
#SBATCH --account=cshlsbs
#SBATCH --gres=gpu:1
#SBATCH --constraint=h100
#SBATCH --exclude=bamgpu23
#SBATCH --cpus-per-task=8
#SBATCH --mem=140G
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/rx191m_%A_%a.log
set -euo pipefail
cd /grid/wsbs/home_norepl/christen/ALBench-S2F
MAN=${RX_MANIFEST:?set RX_MANIFEST}
read -r TAG ARCH META DATA OUTDIR SEED < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$MAN")
echo "cell $TAG | arch $ARCH | data $DATA | seed $SEED"
EXTRA=()
[ "$META" != "-" ] && EXTRA+=(--loop_meta "$META")
.venv/bin/python -u scripts/analysis/mc180_train_legnet_multicell_dec21.py \
  --data "$DATA" --out_dir "$OUTDIR" --cfg e300_wd05 --seed "$SEED" \
  --tag "rx191_${TAG}" --arch "$ARCH" --save_weights "${EXTRA[@]}"
