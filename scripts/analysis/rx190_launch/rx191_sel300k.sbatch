#!/bin/bash
# RESERVOIR comparison: a RANDOM draw of 300,000 from ONE reservoir, then oracle labels for
# exactly those rows. One reservoir per arm, so no rule is choosing composition here -- that
# is what the acquisition comparison does, on a mixed pool, and keeping the two apart is the
# point of running them as separate experiments.
#
# The mutagenesis block is the freshly generated 10% one. Its realised rate was read off the
# generator (mean_mutations=20.0 over 200 bp), not off the parameter: every mutagenesis pool
# already on disk stamps no rate and was built at 5%.
#SBATCH --job-name=rx191s3
#SBATCH --partition=gpuq
#SBATCH --account=cshlsbs
#SBATCH --qos=default
#SBATCH --gres=gpu:1
#SBATCH --constraint=h100
#SBATCH --exclude=bamgpu23
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=06:00:00
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/rx191s3_%A_%a.log
set -euo pipefail
cd /grid/wsbs/home_norepl/christen/ALBench-S2F
P=/grid/koo/home/christen/nov25_extra/rx191/pools
S=/grid/koo/home/christen/nov25_extra/rx191/sel
BANK=/grid/koo/home/christen/nov25_extra/outputs/pm124/bank30k/bench38_ln_e500_wd2_30k_c20_pm124_seed30000
RES=(random motif_shared_core mutagenesis_mr10)
R=${RES[$SLURM_ARRAY_TASK_ID]}
echo "reservoir $R, random draw of 300,000"
if [ ! -s "$S/sel_rx191_${R}_random_300k.npz" ]; then
.venv/bin/python -u -m albench.acquisition.run_al \
  --pool "$P/${R}_400k.npz" --seed-size 0 --bank "$BANK" \
  --method random --select 300000 --cap 400000 --seed 191 \
  --out "$S/sel_rx191_${R}_random_300k.npz"
fi
.venv/bin/python -u scripts/label_pool.py \
  --in "$S/sel_rx191_${R}_random_300k.npz" --out "$S/lab_rx191_${R}_random_300k.npz"
echo DONE_RX191_SEL300K
