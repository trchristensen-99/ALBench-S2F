#!/bin/bash
# ps106: pilot-replicate the POOL-SIZE ladder at the 30k start. It is currently n=1.
#
# WHY THIS IS THE REPLICATE THAT MATTERS. The single-draw ladder reads 0.1663 / 0.1606 /
# 0.1611 / 0.1631 genomic MSE at 60k / 180k / 540k / 1.5M candidates, and that shape was
# reported as "the optimum is 6x the corpus, and more candidates stop helping". But the
# pilot sd for epistemic at this start is ~0.0017, and the 180k-to-540k gap is 0.0005 --
# a fifth of a sigma. The 60k-to-180k step is real (and enormous on designed: 1.652 ->
# 1.179); everything after it is currently indistinguishable from noise. Three independent
# pilots per rung is what separates "saturates at 6x" from "degrades past 6x", and those
# are different library recommendations.
#
# Replication is at the PILOT-BANK level, not the selection seed: for a deterministic rule
# a re-run with a new selection seed reproduces the same batch (measured overlap 1.0000 for
# activity_normalized, 0.9967-1.0000 for epistemic), so selection-seed replicates measure
# nothing. pb87's three disjoint-seed banks give independent weights -> independent
# uncertainty -> independent selections -> independent training seeds.
#
# `random` is carried at every rung as the control: it must stay flat in pool size, and if
# it does not, the rung differences are an artefact of the pool build rather than the rule.
#
# Submitted in three disjoint array ranges across the three independent QOS tiers, so the
# fast, default and slow_nice caps are all in use at once and no cell is run twice:
#   sbatch --qos=fast      --gres=gpu:h100:1 --time=04:00:00 --array=0-5%2    ps106...
#   sbatch --qos=default   --gres=gpu:h100:1 --time=12:00:00 --array=6-17%4   ps106...
#   sbatch --qos=slow_nice --gres=gpu:v100:1 --time=1-00:00:00 --array=18-23%6 ps106...
#SBATCH --job-name=ps106
#SBATCH --partition=gpuq
#SBATCH --account=cshlsbs
#SBATCH --cpus-per-task=8
#SBATCH --mem=220G
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/ps106_%A_%a.log
set -euo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
cd "$REPO"
export PYTHONPATH="$PWD:$PWD/experiments"
export MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp HP_ALLOW_UNSTAMPED=1
mkdir -p "$KOO/logs" "$KOO/outputs/ps106" /tmp/$USER/mpl /tmp/$USER/tmp

SIZES=(60000 180000 540000 1500000)
METHODS=(epistemic random)
PILOTS=(A B C)
TRAIN_A="0=106100001,1=106100002,2=106100003"
TRAIN_B="0=106200001,1=106200002,2=106200003"
TRAIN_C="0=106300001,1=106300002,2=106300003"

SEED=30000; STEP=30000; N=60000
i=$SLURM_ARRAY_TASK_ID
SZ=${SIZES[$(( i / 6 ))]}
j=$(( i % 6 ))
M=${METHODS[$(( j % 2 ))]}
P=${PILOTS[$(( j / 2 ))]}
case $P in
  A) TRAIN=$TRAIN_A; SEL_SEED=0 ;;
  B) TRAIN=$TRAIN_B; SEL_SEED=1 ;;
  C) TRAIN=$TRAIN_C; SEL_SEED=2 ;;
esac
# A PER-PILOT selection seed, which is the difference between a replicate and a re-run.
# `random` never touches the bank, so with one shared seed all three pilots draw the SAME
# rows and differ only in training seed -- measured on the 540k arms, where the three random
# pilots overlap 1.0000 while every bank-driven rule overlaps 0.06-0.21. Their +-0.0001
# spread was training noise on one fixed dataset, not the variability of random selection.

POOL="$KOO/pools/u6_${SZ}.npz"
BANK="$KOO/outputs/pb87/pilot${P}/bench38_ln_e500_wd2_30k_c20"
TAG="u6_${SZ}_${M}_pilot${P}"
OUT="$KOO/outputs/ps106/${TAG}"

[ -f "$POOL" ] || { echo "ps106: candidate pool missing: $POOL"; exit 1; }
n_pt=$(ls "$BANK"/*.pt 2>/dev/null | wc -l)
[ "$n_pt" -ge 3 ] || { echo "ps106: pilot bank $BANK has $n_pt members, need >=3"; exit 1; }

# Score the WHOLE pool. The pool size IS the variable here, so run_al's 200,000 default --
# and the 600,000 k-means++ cap that silently turned the 1.5M diversity rung into a 600k
# one -- would flatten the very axis this job measures. epistemic and random both scale.
CAP=$SZ
echo "ps106 $TAG: pool=$SZ rule=$M pilot=$P cap=$CAP bank=$n_pt members"

NEXT="$KOO/pools/sel_${TAG}_d${N}.npz"
# A selection left over from the shared-seed run would be silently reused, which is the
# exact bug this arm was resubmitted to fix. Refuse a cached selection whose recorded seed
# is not this pilot's.
if [ -f "${NEXT%.npz}_meta.json" ]; then
  .venv/bin/python - "${NEXT%.npz}_meta.json" "$SEL_SEED" <<'PY'
import json, sys
m = json.load(open(sys.argv[1]))
got, want = m.get("seed"), int(sys.argv[2])
if got is not None and int(got) != want:
    raise SystemExit(f"ps106: cached selection was made with seed {got}, this pilot needs {want}")
PY
fi
if [ ! -f "$NEXT" ]; then
  .venv/bin/python -m albench.acquisition.run_al \
    --pool "$POOL" --seed-size "$SEED" --cap "$CAP" \
    --bank "$BANK" --method "$M" --select "$STEP" --seed "$SEL_SEED" --out "$NEXT"
fi
# Confirm the arm actually scored everything, rather than trusting the flag: a capped arm
# is a different experiment wearing this one's name.
.venv/bin/python - "$NEXT" "$CAP" <<'PY'
import json, sys
f, cap = sys.argv[1], int(sys.argv[2])
m = json.load(open(f.replace(".npz", "_meta.json")))
got = m.get("candidates_scored")
if got is not None and got < cap * 0.999:
    raise SystemExit(f"ps106: scored {got:,} of {cap:,} candidates -- this rung is mislabelled")
print(f"ps106: verified {got:,} candidates scored")
PY

if [ -d "$OUT" ] && [ "$(ls "$OUT"/*/*.pt 2>/dev/null | wc -l)" -ge 3 ]; then
  echo "ps106 $TAG already trained; skipping"
else
  .venv/bin/python scripts/program_oct22/bench33_legnet.py \
    --D "$N" --cfg e500_wd2 --seeds "$TRAIN" \
    --ctx 20 --save-weights --pool "$NEXT" --out-root "$OUT"
fi
echo "ps106 $TAG done"
