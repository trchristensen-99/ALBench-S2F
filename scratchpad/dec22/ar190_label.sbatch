#!/bin/bash
# Label one shard of the 600k corpus with the K562 and HepG2 oracle_v3 ensembles.
#
# Two conditions, not three: the SK-N-SH oracle_v3 has 6 of its 10 folds trained (the rest are
# in the queue as o3sk_*), and label_pool_multicell refuses a partial ensemble rather than
# quietly averaging six. Two is also what every existing multi-condition cell in the archive
# uses, so these members stay comparable with the 100k and 300k ones. When folds 6-9 land, the
# same command with --cells k562,hepg2,sknsh adds the third column.
#
# --mode ensemble, not oof, deliberately: every stored training-pool label in this project is
# the 10-fold ensemble mean, including the oracle_labels column the single-condition 600k
# cells train on. Routing only the new columns out-of-fold would put a systematic offset
# between the K562 column and its two neighbours, which is invisible in either column alone
# and lands squarely in the K562-HepG2 difference -- the quantity a cell-type run exists to
# measure. The held-out VALIDATION set stays oof, as it already is.
#SBATCH --job-name=ar190lab
#SBATCH --partition=gpuq
#SBATCH --account=cshlsbs
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/ar190_label_%A_%a.log
#SBATCH --open-mode=append
set -euo pipefail
cd /grid/wsbs/home_norepl/christen/ALBench-S2F
export PYTHONPATH="$PWD:$PWD/experiments" HP_ALLOW_UNSTAMPED=1
export MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp
mkdir -p /tmp/$USER/mpl /tmp/$USER/tmp
D=/grid/koo/home/christen/nov25_extra/pools_multicell/ar190_600k
IN="$D/shard${SLURM_ARRAY_TASK_ID}.npz"
[ -f "$IN" ] || { echo "ar190lab: no $IN"; exit 1; }
if [ -f "$D/shard${SLURM_ARRAY_TASK_ID}.multicell.npz" ]; then
  echo "ar190lab: shard ${SLURM_ARRAY_TASK_ID} already labelled; nothing to do"; exit 0
fi
.venv/bin/python scripts/label_pool_multicell.py label \
  --in "$IN" --outdir "$D" --mode ensemble --cells k562,hepg2
echo "ar190lab: shard ${SLURM_ARRAY_TASK_ID} done"
