#!/bin/bash
# ca107: should acquisition target the CELL-TYPE DIFFERENCE, at the scale we will run?
#
# da103 answered this at the 30k start on a 540k pool: scoring uncertainty on the two-cell
# bank's difference output beat every alternative on r_delta (0.8381, against 0.8295 for the
# mean head, 0.8307 K562, 0.8304 HepG2, 0.8054 random) while costing nothing per cell. That
# is the smallest setting we test and the one collaborators care least about.
#
# This repeats it at the 300k start on the 1.8M pool -- 6x the corpus, which is this week's
# pool-size recommendation and the setting closest to the real order. It matters because the
# cell-type endpoints just showed corpora separate about twice as far on Δ as on either cell
# (0.072 against 0.038 and 0.031 on the whole genomic set), so Δ is where an acquisition
# rule has room to win or lose, and nothing has been measured there above 60k.
#
# ONE SEED PER ARM, deliberately: a 450k x e300 training is long and the meeting is in under
# a day. The selection is written BEFORE training starts, so even an arm that does not
# finish still contributes what it was mainly run for -- the composition of what each rule
# chose, which costs no GPU to analyse. Replication at this rung is ps106's job, not this
# one's, and a single seed is reported as a single seed.
#SBATCH --job-name=ca107
#SBATCH --partition=gpuq
#SBATCH --account=cshlsbs
#SBATCH --cpus-per-task=8
#SBATCH --mem=240G
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/ca107_%A_%a.log
set -euo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
cd "$REPO"
export PYTHONPATH="$PWD:$PWD/experiments" ALBENCH_REPO="$REPO"
export ALBENCH_EVAL_MULTICELL="$KOO/eval_multicell"
export MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp HP_ALLOW_UNSTAMPED=1
mkdir -p "$KOO/logs" "$KOO/outputs/ca107" /tmp/$USER/mpl /tmp/$USER/tmp

# diff = the cell-type axis; mean/k562 = the same rule reading a different scalar, which is
# what separates "two-cell uncertainty helps" from "targeting the difference helps";
# random = the control that must lose.
HEADS=(diff mean k562 random)
POOL="$KOO/pools/g300_u6_1800000.npz"
BANK="$KOO/outputs/dh95/genomic_d300000"
SEED=300000; STEP=150000; N=450000; CFG=e300_wd05
TRAIN="0=107000001"

i=$SLURM_ARRAY_TASK_ID
H=${HEADS[$i]}
TAG="g300_u6_1800k_ct_${H}"

[ -f "$POOL" ] || { echo "ca107: candidate pool missing: $POOL"; exit 1; }
n_pt=$(ls "$BANK"/*.pt 2>/dev/null | wc -l)
[ "$n_pt" -ge 3 ] || { echo "ca107: dual-head bank $BANK has $n_pt members, need >=3"; exit 1; }
echo "ca107 $TAG: head=$H pool=1.8M seed=$SEED select=$STEP bank=$n_pt two-cell members"

NEXT="$KOO/pools/sel_${TAG}_d${N}.npz"
if [ ! -f "$NEXT" ]; then
  if [ "$H" = "random" ]; then
    .venv/bin/python -m albench.acquisition.run_al --pool "$POOL" --seed-size "$SEED" \
      --cap 1800000 --bank "$BANK" --bank-head mean --method random \
      --select "$STEP" --seed 0 --out "$NEXT"
  else
    .venv/bin/python -m albench.acquisition.run_al --pool "$POOL" --seed-size "$SEED" \
      --cap 1800000 --bank "$BANK" --bank-head "$H" --method epistemic \
      --select "$STEP" --seed 0 --out "$NEXT"
  fi
fi
echo "ca107 $TAG: selection written -- this is the part the meeting needs"

# Two-cell labels for the chosen rows: the pool carries K562 only, and a dual-head student
# cannot be trained, nor r_delta scored, without the HepG2 column.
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
print(f"wrote {out} ({len(s):,} rows, both cells)")
PY
fi

.venv/bin/python scratchpad/nov25/bench33_dual.py \
  --D "$N" --cfg "$CFG" --pool "$DUAL" --heads-mode plus_diff \
  --seeds "$TRAIN" --save-weights --out-root "$KOO/outputs/ca107/${TAG}"
echo "ca107 $TAG done"
