#!/bin/bash
# me132: the two arms me128 was missing.
#
# me128 compared the menu against itself. The claim everything rests on -- that a tuned LegNet
# ensemble beats the menu -- was never measured on the same pool, only against remembered
# numbers from a different one, which is not a comparison.
#
# It also showed that forcing a longer horizon makes members WORSE (-0.021 mean val r at 10k),
# because the epoch count and the stopping rule disagree: setting epochs=500 stretches the LR
# schedule while patience 16 halts the run mid-schedule, with the learning rate still high. A
# model whose schedule was sized for 80 epochs and finished beats one whose 500-epoch schedule
# was cut at 100. So the horizon arm that matters is the one neither me128 nor the original
# comparison ran: the full schedule with early stopping out of the way, which is the regime
# the reference LegNet actually trains in (e500_wd2 carries no patience key at all).
#
#   arm 0  tuned LegNet, same pool, many seeds -- the reference, finally matched
#   arm 1  menu, forced horizon AND patience effectively disabled -- the LegNet regime
#
# Both are scored on the same val_v0c rows as me128, so all four arms are comparable, and the
# ensemble is the headline: a menu exists to be stacked, and me128 showed stacking is worth
# +0.016 over the best single member while individually weaker but more varied members stack
# better than stronger near-copies.
#SBATCH --job-name=me132
#SBATCH --partition=gpuq
#SBATCH --account=cshlsbs
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G   # measured: peak 2.3G
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/me132_%A_%a.log
set -euo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
cd "$REPO"
export PYTHONPATH="$PWD:$PWD/experiments" ALBENCH_REPO="$REPO"
export ALBENCH_EVAL_MULTICELL="$KOO/eval_multicell"
export MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp HP_ALLOW_UNSTAMPED=1
mkdir -p "$KOO/logs" "$KOO/outputs/me132" /tmp/$USER/mpl /tmp/$USER/tmp

SIZES=(10000 30000 100000)
CFGS=(e800_wd4 e500_wd2 e500)      # the tuned per-size recipe, the reference LegNet's own
i=$SLURM_ARRAY_TASK_ID
# 0-2: LegNet, one per size. 3-14: the menu arm, each size split over four shards.
# Sharding rather than a smaller k, because --k takes the FIRST k of the stored priority
# order while me128's ens(10) was the BEST 10 of 40 by validation r. Choosing ten from forty
# carries a selection advantage that training ten does not, so a k=10 arm would have been
# compared against a differently-built number.
if [ "$i" -lt 3 ]; then
  ARM=0; D=${SIZES[$i]}; CFG=${CFGS[$i]}; SHARD=0; NSHARD=1
else
  ARM=1; j=$(( i - 3 )); D=${SIZES[$(( j / 4 ))]}; CFG=${CFGS[$(( j / 4 ))]}
  SHARD=$(( j % 4 )); NSHARD=4
fi
POOL="$KOO/pools/me128_genomic_d${D}.npz"
[ -f "$POOL" ] || { echo "me132: me128 never built $POOL"; exit 1; }

if [ "$ARM" -eq 0 ]; then
  TAG="legnet_d${D}"
  echo "me132 $TAG: tuned LegNet $CFG on the me128 pool, 8 seeds"
  # Eight seeds so the LegNet side is an ENSEMBLE too. Comparing a menu ensemble against a
  # single LegNet would flatter the menu for a reason that has nothing to do with the menu.
  SEEDS=""
  for s in 0 1 2 3 4 5 6 7; do SEEDS="${SEEDS}${SEEDS:+,}${s}=132${i}0${s}"; done
  .venv/bin/python scripts/program_oct22/bench33_legnet.py \
    --D "$D" --cfg "$CFG" --seeds "$SEEDS" --ctx 20 --save-weights \
    --pool "$POOL" --out-root "$KOO/outputs/me132/${TAG}"
else
  TAG="menu_nopatience_d${D}"   # shards share one directory; stacking happens after
  export AL_MENU_FORCE_EPOCHS=1
  echo "me132 $TAG: menu at the tuned horizon with early stopping out of the way"
  # A patience larger than any horizon means the schedule runs to its end, which is what the
  # reference LegNet does. The wall-clock cap in the recipe is still the real guard.
  # The same 20 configurations x 2 seeds me128 trained, split four ways so that disabling
  # early stopping -- which makes every member run its full schedule -- still fits a queue.
  .venv/bin/python -m albench.cli menu train \
    --pool "$POOL" --size "$D" --seeds 2 --patience 100000 --shard "${SHARD}/${NSHARD}" \
    --out "$KOO/outputs/me132/${TAG}"
fi

# Report what the members actually trained to. me128's "forced" arm asked for 500 epochs and
# got 45-183, which is the whole reason this cell exists -- so the number is printed rather
# than assumed, and the job does NOT fail on it: a short run is a result here, not an error.
.venv/bin/python - "$KOO/outputs/me132/${TAG}" <<'PY'
import glob, json, sys
from pathlib import Path
out = Path(sys.argv[1])
eps = []
for f in glob.glob(str(out / "**/*.json"), recursive=True):
    try:
        j = json.load(open(f))
    except Exception:
        continue
    for k in ("epochs", "epochs_trained", "best_epoch"):
        if isinstance(j.get(k), int):
            eps.append(j[k])
            break
print(f"me132: {len(eps)} members, epochs {min(eps, default='?')}-{max(eps, default='?')}")
PY
echo "me132 $TAG done"
