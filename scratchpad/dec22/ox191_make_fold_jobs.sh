#!/bin/bash
# Generate and submit one job per fold for the SK-N-SH oracle (arm ox191).
#
# One job per fold runs Stage 1 then Stage 2 back to back. The HepG2 build chained them as two
# slow_nice jobs; slow_nice is preemptible and has repeatedly killed multi-hour runs here, and the
# measured cost is ~17 min (S1) + ~27 min (S2) per fold on an H100, so the whole fold fits inside
# one non-preemptible qos=default slot with hours to spare.
R=/grid/wsbs/home_norepl/christen/ALBench-S2F
OUT=$R/outputs/oracle_v3_sknsh
CACHE=$OUT/cache
for K in $(seq 0 9); do
  mkdir -p $OUT/s1/fold_$K $OUT/s2/fold_$K
  cat > $OUT/o3sk_fold_$K.sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=o3sk_$K
#SBATCH --partition=gpuq --account=cshlsbs
#SBATCH --qos=default
#SBATCH --gres=gpu:1 --constraint=h100 --exclude=bamgpu23
#SBATCH --cpus-per-task=8 --mem=90G
#SBATCH --time=11:30:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@240
#SBATCH --output=$OUT/s2/fold_$K/slurm_%j.log
cd $R
set +u; source /etc/profile.d/modules.sh; [ -f ~/.bash_profile ] && source ~/.bash_profile || true; set -u
source .venv/bin/activate
export PYTHONPATH="\$PWD:\$PWD/experiments" PYTHONUNBUFFERED=1 TQDM_DISABLE=1
export PATH=/cm/shared/apps/slurm/current/bin:\$PATH
trap 'echo "[trap] USR1 near wall limit: requeueing"; scontrol requeue \$SLURM_JOB_ID; exit 0' USR1
set -e
# Stage 1: frozen encoder, fresh head. --unfreeze-blocks "" is what makes this Stage 1.
python experiments/train_oracle_s2_v2.py \\
  --cache-dir $CACHE \\
  --output-dir $OUT/s1/fold_$K --fold-id $K --n-folds 10 \\
  --folds-npy $CACHE/poolmap_sknsh_train.npy \\
  --pad-mode context --shift-mode crop --max-shift 15 \\
  --unfreeze-blocks "" --epochs 30 --resume
# Stage 2: initialise from the fold's own Stage 1, unfreeze the whole encoder.
python experiments/train_oracle_s2_v2.py \\
  --cache-dir $CACHE \\
  --stage1-dir $OUT/s1/fold_$K \\
  --output-dir $OUT/s2/fold_$K --fold-id $K --n-folds 10 \\
  --folds-npy $CACHE/poolmap_sknsh_train.npy \\
  --pad-mode context --shift-mode crop --max-shift 15 \\
  --unfreeze-blocks all --encoder-lr 1e-4 --epochs 30 --resume
EOF
  JID=$(/cm/shared/apps/slurm/current/bin/sbatch --parsable $OUT/o3sk_fold_$K.sbatch)
  echo "$K $JID"
done
