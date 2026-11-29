#!/bin/bash
# da103: acquisition driven by a two-cell student, including the axis only it has.
#
# With one student per cell, "where is the model uncertain" has one answer. With a two-cell
# student it has four, and they are different experiments:
#
#   k562 / hepg2   uncertain about one cell. The single-cell question, asked twice.
#   mean           uncertain about both. The obvious default.
#   diff           uncertain about the DIFFERENCE between them. This is the one a two-cell
#                  library exists for: sequences the model cannot place relative to each
#                  other are the ones whose measurement resolves cell specificity, and
#                  they need not be sequences either head finds hard on its own.
#
# `random` is here as the floor, as always. The bank is a dh95 two-headed student, loaded
# through the multi-output support in LegNetBank.
#SBATCH --job-name=da103
#SBATCH --partition=gpuq
#SBATCH --account=cshlsbs
#SBATCH --qos=slow_nice
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=220G
#SBATCH --time=1-00:00:00
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/da103_%A_%a.log
#SBATCH --array=0-4%5
set -euo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
cd "$REPO"
export PYTHONPATH="$PWD:$PWD/experiments" ALBENCH_REPO="$REPO"
export ALBENCH_EVAL_MULTICELL="$KOO/eval_multicell"
export MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp HP_ALLOW_UNSTAMPED=1
mkdir -p "$KOO/logs" "$KOO/outputs/da103" "$KOO/pools" /tmp/$USER/mpl /tmp/$USER/tmp

HEADS=(k562 hepg2 mean diff random)
i=$SLURM_ARRAY_TASK_ID
H=${HEADS[$i]}
BANK="$KOO/outputs/dh95/genomic_d30000"
POOL="$KOO/pools/u6_540000.npz"
SEED=30000; STEP=30000; N=60000
TAG="u6_540k_dualacq_${H}"

[ -f "$POOL" ] || { echo "da103: candidate pool missing"; exit 1; }
n_pt=$(ls "$BANK"/*.pt 2>/dev/null | wc -l)
[ "$n_pt" -ge 3 ] || { echo "da103: dual-head bank $BANK has $n_pt members, need >=3 (dh95)"; exit 1; }
echo "da103 $TAG: two-cell bank, uncertainty on '$H'"

NEXT="$KOO/pools/sel_${TAG}_d${N}.npz"
if [ ! -f "$NEXT" ]; then
  if [ "$H" = "random" ]; then
    .venv/bin/python -m albench.acquisition.run_al --pool "$POOL" --seed-size "$SEED" \
      --cap 540000 --bank "$BANK" --method random --select "$STEP" --seed 0 --out "$NEXT"
  else
    .venv/bin/python -m albench.acquisition.run_al \
      --pool "$POOL" --seed-size "$SEED" --cap 540000 --bank-head "$H" \
      --bank "$BANK" --method epistemic --select "$STEP" --seed 0 --out "$NEXT"
  fi
fi

# The selection carries only K562 labels: it was chosen out of a pool built from the
# single-cell nested pools. A two-cell student needs the HepG2 column too, so the chosen
# 60,000 are relabelled before training -- about three minutes of oracle time, and the
# alternative would be training the two-cell arm on a corpus the other arms do not share.
DUAL="$KOO/pools/dual_${TAG}_d${N}.npz"
if [ ! -f "$DUAL" ]; then
  .venv/bin/python scripts/label_pool_multicell.py label \
    --in "$NEXT" --outdir "$KOO/pools" --cells hepg2 --mode ensemble
  .venv/bin/python - "$NEXT" "$KOO/pools/$(basename "$NEXT" .npz).multicell.npz" "$DUAL" <<'PY'
import sys
import numpy as np
sel, lab, out = sys.argv[1:4]
r, z = np.load(sel, allow_pickle=True), np.load(lab, allow_pickle=True)
y = np.asarray(z["hepg2_label"], np.float32)
s = np.asarray(r["sequences"], dtype=object)
if len(y) != len(s):
    raise SystemExit(f"{len(y)} HepG2 labels for {len(s)} sequences")
if not np.isfinite(y).all():
    raise SystemExit("non-finite HepG2 labels; refusing to write a pool the trainer accepts")
np.savez_compressed(out, sequences=s, oracle_labels=r["oracle_labels"], hepg2_label=y,
                    oracle_id=np.array("oracle_v3"), strategy=r["strategy"], seed=r["seed"])
print(f"  wrote {out} n={len(s):,}")
PY
fi

# Judged on all four numbers rather than on K562 alone -- a batch chosen for the
# difference should be read on the difference.
.venv/bin/python scratchpad/nov25/bench33_dual.py \
  --D "$N" --cfg e500_wd2 --pool "$DUAL" \
  --seeds 0=103236470,1=103236471,2=103236472 --save-weights \
  --out-root "$KOO/outputs/da103/${TAG}" 2>&1 | tail -4
echo "da103 $TAG done"
