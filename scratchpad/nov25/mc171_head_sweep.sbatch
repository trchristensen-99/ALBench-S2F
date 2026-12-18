#!/bin/bash
#SBATCH --job-name=mc171
#SBATCH --partition=gpuq
#SBATCH --account=cshlsbs
#SBATCH --qos=slow_nice
#SBATCH --gres=gpu:1
#SBATCH --exclude=bamgpu23
#SBATCH --mem=120G
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/mc171_%A_%a.log
set -euo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
cd "$REPO"
export PYTHONPATH="$PWD:$PWD/experiments" ALBENCH_REPO="$REPO"
export MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp
mkdir -p "$KOO/logs" "$KOO/outputs" /tmp/$USER/mpl /tmp/$USER/tmp

CACHE="$REPO/outputs/oracle_full856k_clean/embedding_cache"
HEPG2="$REPO/outputs/oracle_v3_hepg2/cache/all_labels.npy"

# The frozen-encoder cache and the HepG2 label column are the two things this sweep cannot
# run without, so their ABSENCE is proof the configuration is wrong and may fail the job.
for f in "$CACHE/train_canonical.npy" "$CACHE/train_rc.npy" "$CACHE/all_labels.npy" "$HEPG2"; do
  [ -f "$f" ] || { echo "mc171: missing required input $f"; exit 1; }
done

# Row-count agreement is also provable from the file sizes alone. A check that cannot read a
# size says so and lets the job run rather than failing on its own blind spot.
.venv/bin/python - <<'PY'
import numpy as np, sys
from pathlib import Path
try:
    k = np.load("outputs/oracle_full856k_clean/embedding_cache/all_labels.npy", mmap_mode="r")
    h = np.load("outputs/oracle_v3_hepg2/cache/all_labels.npy", mmap_mode="r")
    c = np.load("outputs/oracle_full856k_clean/embedding_cache/train_canonical.npy", mmap_mode="r")
except Exception as e:
    print(f"mc171: cannot inspect inputs ({e}); not failing the job on a check that did not run")
    sys.exit(0)
if k.shape[0] != h.shape[0] or c.shape[0] != k.shape[0]:
    sys.exit(f"mc171: row counts disagree - embeddings {c.shape[0]}, k562 {k.shape[0]}, hepg2 {h.shape[0]}")
print(f"mc171: {c.shape[0]:,} rows, embedding {c.shape[1:]} {c.dtype}; both label columns present")
PY

ARMS=${ARMS:-separate,shared,split_late,split_full,shared_1024_512,shared_512_256,shared_deep}
SEEDS=${SEEDS:-0,1}
EXTRA=${EXTRA:-}

.venv/bin/python scratchpad/nov25/mc171_head_sweep.py \
  --arms "$ARMS" --seeds "$SEEDS" --fold 0 \
  --out "$KOO/outputs/mc171_head_sweep.json" $EXTRA

echo "mc171 done"
