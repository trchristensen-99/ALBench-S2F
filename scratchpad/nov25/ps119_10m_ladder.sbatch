#!/bin/bash
# ps119: the pool-size ladder on the 10M pools, three independent replicates.
#
# This is the experiment the 1.8M ceiling was blocking. Each replicate is its own generation
# seed, so for the first time the spread includes pool-construction variance rather than only
# bank, selection and training seeds.
#
# Sizes are PREFIXES of the replicate's own pool. The pool was written with the six
# reservoirs interleaved round-robin, so a prefix carries the full mixture and a bigger rung
# strictly contains the smaller ones -- the comparison varies only how much there was to
# choose from. run_al's --cap would instead draw a fresh random subsample at each size, which
# is also valid but is NOT nested, and nestedness is what makes the rungs comparable.
#
# Candidates are unlabelled: nothing in a selection rule reads their labels, so only the
# 150,000 chosen rows go through the oracle afterwards. That is the change that makes 10M
# affordable at all -- labelling the whole pool would be about nine hours per cell.
#SBATCH --job-name=ps119
#SBATCH --partition=gpuq
#SBATCH --account=cshlsbs
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G   # measured: peak 16.0G, but it slices a 10M pool
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/ps119_%A_%a.log
set -euo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
cd "$REPO"
export PYTHONPATH="$PWD:$PWD/experiments" ALBENCH_REPO="$REPO"
export ALBENCH_EVAL_MULTICELL="$KOO/eval_multicell"
export MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp HP_ALLOW_UNSTAMPED=1
mkdir -p "$KOO/logs" "$KOO/outputs/ps119" /tmp/$USER/mpl /tmp/$USER/tmp

SIZES=(600000 1800000 5000000 10000000)
RULES=(epistemic random)
i=$SLURM_ARRAY_TASK_ID
REP=$(( i / 8 + 1 ))
j=$(( i % 8 ))
SZ=${SIZES[$(( j / 2 ))]}
RULE=${RULES[$(( j % 2 ))]}
SEED=300000; STEP=150000; N=450000
TAG="rep${REP}_${SZ}_${RULE}"
BIG="$KOO/pools/big10M_rep${REP}.npz"
[ -f "$BIG" ] || { echo "ps119: pool missing: $BIG"; exit 1; }

# Prefix slice: seed rows + the first SZ candidates of this replicate's pool.
SLICE="$KOO/pools/pre_rep${REP}_${SZ}.npz"
if [ ! -f "$SLICE" ]; then
  .venv/bin/python - "$BIG" "$SEED" "$SZ" "$SLICE" <<'PY'
import sys
import numpy as np
big, seed_n, sz, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
z = np.load(big, allow_pickle=True)
s = np.asarray(z["sequences"], dtype=object)
y = np.asarray(z["oracle_labels"], np.float32)
src = np.asarray(z["source"], dtype=object)
# Clamp rather than fail. Generation asks for N candidates and dedupe removes a few, so the
# top rung is a couple of hundred short of its nominal size -- which is a naming detail, not
# a different experiment. The actual count is printed and re-checked after acquisition.
keep = min(seed_n + sz, len(s))
if keep < seed_n + sz:
    print(f"note: pool holds {len(s) - seed_n:,} candidates, {seed_n + sz - keep:,} short of the nominal {sz:,}")
np.savez_compressed(out, sequences=s[:keep], oracle_labels=y[:keep], source=src[:keep],
                    strategy=str(z.get("strategy", "")), seed=int(z["seed"]),
                    oracle_id="oracle_v3")
print(f"prefix: {seed_n:,} labelled seed + {sz:,} candidates = {keep:,} rows")
PY
fi

NEXT="$KOO/pools/sel_ps119_${TAG}_d${N}.npz"
if [ ! -f "$NEXT" ]; then
  .venv/bin/python -m albench.acquisition.run_al \
    --pool "$SLICE" --seed-size "$SEED" --cap "$SZ" \
    --bank "$KOO/outputs/pb89/pilotA/bench38_ln_e300_wd05_300k_c20" \
    --method "$RULE" --select "$STEP" --seed 0 --out "$NEXT"
fi
# The size IS the variable, so confirm it rather than trusting the flag.
.venv/bin/python - "$NEXT" "$SLICE" "$SEED" <<'PY'
import json, sys
import numpy as np
m = json.load(open(sys.argv[1].replace(".npz", "_meta.json")))
avail = len(np.load(sys.argv[2], allow_pickle=True)["sequences"]) - int(sys.argv[3])
got = m.get("candidates_scored")
if got is not None and got < avail * 0.999:
    raise SystemExit(f"ps119: scored {got:,} of the {avail:,} available -- this rung is mislabelled")
print(f"ps119: verified {got:,} candidates scored (pool held {avail:,})")
PY

# Only now does anything need the oracle: the 150,000 that were actually chosen.
LAB="$KOO/pools/lab_ps119_${TAG}_d${N}.npz"
if [ ! -f "$LAB" ]; then
  .venv/bin/python scripts/label_pool_multicell.py label \
    --in "$NEXT" --outdir "$KOO/pools" --cells k562 --mode ensemble
  .venv/bin/python - "$NEXT" "$KOO/pools/$(basename "$NEXT" .npz).multicell.npz" "$LAB" <<'PY'
import sys
import numpy as np
sel, lab, out = sys.argv[1:4]
r, z = np.load(sel, allow_pickle=True), np.load(lab, allow_pickle=True)
y = np.asarray(z["k562_label"], np.float32)
s = np.asarray(r["sequences"], dtype=object)
seed_y = np.asarray(r["oracle_labels"], np.float32)
# The seed rows already had real labels; only the newly chosen rows were NaN.
y = np.where(np.isfinite(seed_y), seed_y, y)
if not np.isfinite(y).all():
    raise SystemExit("ps119: labels still non-finite after relabelling")
np.savez_compressed(out, sequences=s, oracle_labels=y, oracle_id=np.array("oracle_v3"),
                    strategy=str(r["strategy"]), seed=int(r["seed"]))
print(f"wrote {out}: {len(s):,} rows, all labelled")
PY
fi

.venv/bin/python scripts/program_oct22/bench33_legnet.py \
  --D "$N" --cfg e300_wd05 --seeds "0=119${REP}001,1=119${REP}002,2=119${REP}003" \
  --ctx 20 --save-weights --pool "$LAB" --out-root "$KOO/outputs/ps119/${TAG}"
echo "ps119 $TAG done"
