#!/bin/bash
# ya152: S2 at batch sizes that suit a large encoder, with the learning rate scaled to match.
#
# ya134 sweeps batch 64-256 for 50 epochs, which is 0.9M-3.8M gradient steps through an
# unfrozen AlphaGenome. None of its cells has produced a score in two days. Two changes,
# both of which cut cost rather than capability:
#
#   BATCH    512 and 1024. A large model at batch 64 leaves the GPU mostly idle between
#            tiny kernels, so this is faster per EXAMPLE as well as per step.
#   EPOCHS   12 with warmup 2. Fifty passes over 4.85M examples is a from-scratch budget;
#            a warm-started fine-tune that needs fifty passes is not converging anyway, and
#            early stopping (patience 10) will cut it short if it is still improving.
#
# The learning rate moves with the batch, since a 16x larger batch at a fixed rate is a
# much smaller effective step -- holding lr while raising batch would confound the two.
#SBATCH --job-name=ya152
#SBATCH --partition=gpuq
#SBATCH --account=cshlsbs
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=1-00:00:00
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/ya152_%A_%a.log
set -euo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
cd "$REPO"
export PYTHONPATH="$PWD:$PWD/experiments" MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp
mkdir -p "$KOO/logs" /tmp/$USER/mpl /tmp/$USER/tmp

BS=(512 512 512 512 1024 1024 1024 1024)
LR=(3e-4 1e-3 3e-3 1e-2 1e-3 3e-3 1e-2 3e-2)
i=$SLURM_ARRAY_TASK_ID
B=${BS[$i]}; L=${LR[$i]}
OUT="$KOO/outputs/ya152/bs${B}_lr${L}"
mkdir -p "$OUT"
export S2_EPOCHS=12 S2_WARMUP_EPOCHS=2
echo "ya152: batch=$B encoder-lr=$L epochs=12 (warmup 2) -> $OUT"

.venv/bin/python experiments/train_ag_yeast_s2_oracle.py \
  --fold-id 0 --encoder-lr "$L" --batch-size "$B" --out-dir "$OUT"

.venv/bin/python - "$OUT" "$B" "$L" <<'PY'
import glob, json, sys
out, b, lr = sys.argv[1], sys.argv[2], sys.argv[3]
best = None
for f in glob.glob(f"{out}/**/metrics.json", recursive=True):
    d = json.load(open(f))
    p = (d.get("dream_test") or {}).get("pearson")
    if isinstance(p, (int, float)):
        best = p if best is None else max(best, p)
        print(f"  {f}: train {d.get('train_minutes')} min")
if best is None:
    # Nothing to compare, so nothing is claimed: the job did not prove this setting wrong.
    print(f"ya152 bs={b} lr={lr}: no dream_test score written")
else:
    print(f"ya152 bs={b} lr={lr}: test r = {best:.4f}   "
          f"[S1 best 0.6382, DREAM-RNN 0.9647]")
PY
echo "ya152 bs=$B lr=$L done"
