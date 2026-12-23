#!/bin/bash
# Merge the scoring shards, rank 60M candidates by ensemble disagreement, take 300k, then
# send ONLY those to the oracle. CPU for the merge and the ranking; the labelling step needs
# the GPU, so it is a separate job chained behind this one.
#SBATCH --job-name=rx192unc
#SBATCH --partition=cpuq
#SBATCH --account=cshlsbs
#SBATCH --qos=cpuq_base
#SBATCH --cpus-per-task=8
#SBATCH --mem=320G
#SBATCH --time=04:00:00
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/rx192unc_%j.log
set -euo pipefail
cd /grid/wsbs/home_norepl/christen/ALBench-S2F
C=/grid/koo/home/christen/nov25_extra/rx191/cache
P=/grid/koo/home/christen/nov25_extra/rx191/pools/rx192_pool_60M.npz
MEM="legnet d1c48_dilresnet c187_densenet c1_a02 c1_a07"
.venv/bin/python -u scripts/analysis/rx192_merge_shards_dec22.py \
  --cache "$C" --tag p60M --members $MEM --n_shards 6 --pool "$P" --preds_only
.venv/bin/python -u scripts/analysis/rx192_uncertainty_select_dec22.py \
  --pool "$P" --cache $(for m in $MEM; do echo -n "$C/p60M_${m}.npz "; done) \
  --select 300000 --out /grid/koo/home/christen/nov25_extra/rx191/sel/sel_rx191_mixed6_uncertainty_300k.npz
