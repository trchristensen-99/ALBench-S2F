#!/bin/bash
# Submit the out-of-fold pool scoring array for one cell: ox191_submit_oof.sh <cell> [folds...]
#
# Short jobs (~85k sequences, both strands, one fold model), so slow_nice is the right queue:
# a preemption costs one job, the script skips a fold whose output already exists, and the
# untyped --gres keeps it off the h100 TRES counter.
CELL=$1; shift
R=/grid/wsbs/home_norepl/christen/ALBench-S2F
OUT=$R/outputs/oracle_v3_sknsh/oof
mkdir -p $OUT/logs
for K in "$@"; do
  cat > $OUT/logs/oof_${CELL}_$K.sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=oof_${CELL}_$K
#SBATCH --partition=gpuq --account=cshlsbs
#SBATCH --qos=slow_nice
#SBATCH --gres=gpu:1 --constraint=h100 --exclude=bamgpu23
#SBATCH --cpus-per-task=4 --mem=64G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=$OUT/logs/oof_${CELL}_${K}_%j.log
cd $R
set +u; source /etc/profile.d/modules.sh; [ -f ~/.bash_profile ] && source ~/.bash_profile || true; set -u
source .venv/bin/activate
export PYTHONPATH="\$PWD:\$PWD/experiments" PYTHONUNBUFFERED=1 TQDM_DISABLE=1
set -e
python scripts/analysis/ox191_oof_predict_dec22.py \\
  --stage predict --cell $CELL --fold-id $K --out-dir $OUT
EOF
  JID=$(/cm/shared/apps/slurm/current/bin/sbatch --parsable $OUT/logs/oof_${CELL}_$K.sbatch)
  echo "$CELL fold $K -> $JID"
done
