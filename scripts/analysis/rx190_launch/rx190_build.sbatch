#!/bin/bash
# Stage 3: 639k measured base ++ the acquired 100k, one training file per cell. CPU only.
#SBATCH --job-name=rx190bld
#SBATCH --partition=cpuq
#SBATCH --account=cshlsbs
#SBATCH --qos=cpuq_base
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/rx190bld_%A_%a.log
set -euo pipefail
cd /grid/wsbs/home_norepl/christen/ALBench-S2F
MAN=/grid/koo/home/christen/nov25_extra/bin/rx190_build.tsv
read -r TAG SRC OUT RES RULE REP < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$MAN")
echo "cell $TAG | $SRC -> $OUT"
.venv/bin/python -u scripts/analysis/rx190_build_arm_data_dec22.py \
  --base /grid/koo/home/christen/nov25_extra/outputs/mc180/mc180_data.npz \
  --sel "$SRC" --out "$OUT" --n_add 100000 \
  --reservoir "$RES" --rule "$RULE" --rep "$REP"
