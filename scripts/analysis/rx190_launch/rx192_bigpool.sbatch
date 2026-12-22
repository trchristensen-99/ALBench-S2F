#!/bin/bash
# Two sizes on purpose. The 10M pool guarantees the acquisition arms can run at all; the
# large one is what the final study's regime actually looks like, and building both means
# the per-stage cost curve has two points to extrapolate from rather than one.
#SBATCH --job-name=rx192bp
#SBATCH --partition=cpuq
#SBATCH --account=cshlsbs
#SBATCH --qos=cpuq_base
#SBATCH --cpus-per-task=8
#SBATCH --mem=360G
#SBATCH --time=12:00:00
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/rx192bp_%A_%a.log
set -euo pipefail
cd /grid/wsbs/home_norepl/christen/ALBench-S2F
P=/grid/koo/home/christen/nov25_extra/pools
O=/grid/koo/home/christen/nov25_extra/rx191/pools
case $SLURM_ARRAY_TASK_ID in
  0) IN="$P/big10M_rep1.npz"; OUT="$O/rx192_pool_10M.npz" ;;
  1) IN="$P/big10M_rep1.npz $P/big10M_rep2.npz $P/big10M_rep3.npz $P/big10M_rep4.npz $P/big10M_rep5.npz $P/big10M_rep6.npz"; OUT="$O/rx192_pool_60M.npz" ;;
esac
.venv/bin/python -u scripts/analysis/rx192_build_big_pool_dec22.py --inputs $IN --out "$OUT"
