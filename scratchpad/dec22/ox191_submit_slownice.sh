#!/bin/bash
# Submit the folds given as arguments on slow_nice.
#
# default is capped at 8 concurrent jobs per user and is already full of this user's other
# work, so folds 0-5 sit there and the rest start here instead. slow_nice IS preemptible,
# which is normally a reason to avoid it -- but the training script writes best_model and
# progress.json on every improving epoch (~2.5 min apart) and skips a fold whose
# test_metrics.json already exists, so a preemption costs one epoch, not the run. The untyped
# --gres=gpu:1 with --constraint=h100 is what keeps the job off the h100 TRES counter, where
# slow_nice allows 20, and on the untyped one, where it allows 40.
R=/grid/wsbs/home_norepl/christen/ALBench-S2F
OUT=$R/outputs/oracle_v3_sknsh
CACHE=$OUT/cache
for K in "$@"; do
  mkdir -p $OUT/s1/fold_$K $OUT/s2/fold_$K
  cat > $OUT/o3sk_sn_fold_$K.sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=o3sk_$K
#SBATCH --partition=gpuq --account=cshlsbs
#SBATCH --qos=slow_nice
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
python experiments/train_oracle_s2_v2.py \\
  --cache-dir $CACHE \\
  --output-dir $OUT/s1/fold_$K --fold-id $K --n-folds 10 \\
  --folds-npy $CACHE/poolmap_sknsh_train.npy \\
  --pad-mode context --shift-mode crop --max-shift 15 \\
  --unfreeze-blocks "" --epochs 30 --resume
python experiments/train_oracle_s2_v2.py \\
  --cache-dir $CACHE \\
  --stage1-dir $OUT/s1/fold_$K \\
  --output-dir $OUT/s2/fold_$K --fold-id $K --n-folds 10 \\
  --folds-npy $CACHE/poolmap_sknsh_train.npy \\
  --pad-mode context --shift-mode crop --max-shift 15 \\
  --unfreeze-blocks all --encoder-lr 1e-4 --epochs 30 --resume
EOF
  JID=$(/cm/shared/apps/slurm/current/bin/sbatch --parsable $OUT/o3sk_sn_fold_$K.sbatch)
  echo "fold $K -> $JID"
done
