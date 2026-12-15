#!/bin/bash
# pm124 step 0: the small seed corpus and the bank that scores candidates against it.
#
# The composition grid needs the SELECTION to be most of the training corpus, otherwise a
# change of composition is diluted by a seed that dwarfs it -- in ps119 the 150,000 selected
# rows sat on a 300,000-row seed, so two very different selections shared two thirds of their
# corpus. Here the seed is 30,000 and the selection is 30,000, so composition acts on half.
#
# The bank must be trained on THAT seed. Scoring a 30k-seeded loop with the 300k bank would
# measure uncertainty under a model that has already seen ten times the data the loop has,
# which is a different and much flatter uncertainty surface.
#SBATCH --job-name=pm124b
#SBATCH --partition=gpuq
#SBATCH --account=cshlsbs
#SBATCH --qos=slow_nice
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G   # measured: bank training only
#SBATCH --time=1-00:00:00
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/pm124b_%j.log
set -euo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
cd "$REPO"
export PYTHONPATH="$PWD:$PWD/experiments" ALBENCH_REPO="$REPO"
export ALBENCH_EVAL_MULTICELL="$KOO/eval_multicell"
export MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp HP_ALLOW_UNSTAMPED=1
mkdir -p "$KOO/logs" "$KOO/outputs/pm124" /tmp/$USER/mpl /tmp/$USER/tmp

SEEDN=30000
SEEDPOOL="$KOO/pools/pm124_seed${SEEDN}.npz"
if [ ! -f "$SEEDPOOL" ]; then
  .venv/bin/python - "$KOO/pools/big10M_rep1.npz" "$SEEDN" "$SEEDPOOL" <<'PY'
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

OUT="$KOO/outputs/pm124/bank30k"
.venv/bin/python scripts/program_oct22/bench33_legnet.py \
  --D "$SEEDN" --cfg e500_wd2 --seeds "0=1240001,1=1240002,2=1240003" \
  --ctx 20 --save-weights --pool "$SEEDPOOL" --out-root "$OUT"

# Record where the checkpoints landed rather than predicting the directory name: three
# different naming conventions are in use and a guessed path reads as a dead run.
BANK=$(dirname "$(find "$OUT" -name '*.pt' | head -1)")
[ -n "$BANK" ] || { echo "pm124b: no .pt written -- --save-weights did not take"; exit 1; }
N=$(find "$BANK" -name '*.pt' | wc -l)
[ "$N" -ge 2 ] || { echo "pm124b: only $N checkpoint(s); epistemic uncertainty needs >=2"; exit 1; }
echo "$BANK" > "$KOO/outputs/pm124/bank_path.txt"
echo "pm124b done: $N members in $BANK"
