#!/bin/bash
# yd206: does the yeast split leak? Measured on the 600k corpus and on 1M.
#SBATCH --job-name=yd206
#SBATCH --partition=cpuq
#SBATCH --account=cshlsbs
#SBATCH --qos=cpuq_base
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/yd206_%j.log
set -uo pipefail
cd /grid/wsbs/home_norepl/christen/ALBench-S2F
export PYTHONPATH="$PWD:$PWD/experiments"
mkdir -p /grid/koo/home/christen/nov25_extra/outputs/yd206
for D in 600000 1000000; do
  echo "########## corpus random_d${D} ##########"
  .venv/bin/python scripts/yeast/audit_split.py \
    --corpus outputs/yeast_corpus/random_d${D}.npz \
    --val outputs/yeast_corpus/val_dream20k.npz \
    --out /grid/koo/home/christen/nov25_extra/outputs/yd206/split_random_d${D}.json
done
echo "########## corpus pair_GluGly_d600000 ##########"
.venv/bin/python scripts/yeast/audit_split.py \
  --corpus outputs/yeast_corpus/pair_GluGly_d600000.npz \
  --val outputs/yeast_corpus/val_dream20k.npz \
  --out /grid/koo/home/christen/nov25_extra/outputs/yd206/split_pair_d600000.json
