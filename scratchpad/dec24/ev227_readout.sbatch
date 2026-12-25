#!/bin/bash
# ev227: prove the COMPARISON path, not just the training path. The point of the arm is
# "which algorithm finds better models", and that question is answered by our own readout
# scripts reading evoloop's designs and our loop's cells in one call. If that needs a
# conversion step, it will not be done.
#
# The smoke cell has three models at D=10k; our loop's cells are at D=300k, so the NUMBERS
# here mean nothing. What is being checked is that the files parse, the model ids and the
# val_pearson floor work, and that the residual correlation is computed on aligned rows --
# both searches validate on the same 29,449 chr19/21/X sequences, which is the only reason
# the two sets of residuals can be correlated at all.
#SBATCH --job-name=ev227ro
#SBATCH --partition=cpuq
#SBATCH --account=cshlsbs
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/ev227_readout_%j.log
set -u
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
K=/grid/koo/home/christen/nov25_extra
cd "$REPO"
export PYTHONPATH="$PWD:$PWD/experiments" MPLCONFIGDIR=/tmp/$USER/mpl
mkdir -p /tmp/$USER/mpl

echo "########## truncation: who ran out of clock ##########"
.venv/bin/python scratchpad/dec23/ar195_truncation.py "$K/outputs/evoloop_k562/smoke2"

echo
echo "########## diversity: evoloop's smoke cell beside one of our loop's cells ##########"
# The honest baseline is a REPLICATE of one configuration, so the comparison cell is a
# w1x8 pair, not an arbitrary one.
.venv/bin/python scratchpad/dec23/ar195_diversity.py \
  "$K/outputs/evoloop_k562/smoke2" "$K/outputs/ar195/w1x8_n2_d300000" --min_r 0.0

echo
echo "########## axes ##########"
.venv/bin/python scratchpad/dec23/ar195_axes.py "$K/outputs/evoloop_k562/smoke2" --min_r 0.0 || true
