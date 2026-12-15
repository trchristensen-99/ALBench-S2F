#!/bin/bash
# Banks for the replicate pools (Stage B block B4).
#
# A replicate has to be independent in both halves: its own seed corpus AND its own
# candidates. Scoring replicate 2's candidates with replicate 1's bank would share the model
# across "independent" draws, so the spread would understate the real variance -- which is the
# precise quantity B4 exists to measure, since Stage A's OOD numbers rest on one pool.
#SBATCH --job-name=pm125b
#SBATCH --partition=gpuq
#SBATCH --account=cshlsbs
#SBATCH --qos=slow_nice
#SBATCH --gres=gpu:1
#SBATCH --exclude=bamgpu23
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G   # measured: bank training only
#SBATCH --time=1-00:00:00
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/pm125b_%A_%a.log
set -euo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
cd "$REPO"
export PYTHONPATH="$PWD:$PWD/experiments" ALBENCH_REPO="$REPO"
export ALBENCH_EVAL_MULTICELL="$KOO/eval_multicell"
export MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp HP_ALLOW_UNSTAMPED=1
mkdir -p "$KOO/logs" "$KOO/outputs/pm124" /tmp/$USER/mpl /tmp/$USER/tmp

REP=$SLURM_ARRAY_TASK_ID
SEEDN=30000
SEEDPOOL="$KOO/pools/pm124_seed${SEEDN}_rep${REP}.npz"
if [ ! -f "$SEEDPOOL" ]; then
  .venv/bin/python - "$KOO/pools/big10M_rep${REP}.npz" "$SEEDN" "$SEEDPOOL" <<'PY'
import sys
import numpy as np
big, n, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
z = np.load(big, allow_pickle=True)
y = np.asarray(z["oracle_labels"], np.float32)[:n]
if not np.isfinite(y).all():
    raise SystemExit(f"the first {n:,} rows of {big} are not all labelled")
np.savez_compressed(out, sequences=np.asarray(z["sequences"], dtype=object)[:n],
                    oracle_labels=y, oracle_id=np.array("oracle_v3"),
                    strategy=str(z.get("strategy", "")), seed=int(z["seed"]))
print(f"seed corpus {out}: {n:,} labelled rows, activity sd {y.std():.3f}")
PY
fi

OUT="$KOO/outputs/pm124/bank30k_rep${REP}"
.venv/bin/python scripts/program_oct22/bench33_legnet.py \
  --D "$SEEDN" --cfg e500_wd2 --seeds "0=124${REP}001,1=124${REP}002,2=124${REP}003" \
  --ctx 20 --save-weights --pool "$SEEDPOOL" --out-root "$OUT"

BANK=$(dirname "$(find "$OUT" -name '*.pt' | head -1)")
[ -n "$BANK" ] || { echo "pm125b: no .pt written"; exit 1; }
N=$(find "$BANK" -name '*.pt' | wc -l)
[ "$N" -ge 2 ] || { echo "pm125b: only $N checkpoint(s); epistemic uncertainty needs >=2"; exit 1; }
echo "$BANK" > "$KOO/outputs/pm124/bank_path_rep${REP}.txt"
echo "pm125b rep$REP done: $N members in $BANK"
