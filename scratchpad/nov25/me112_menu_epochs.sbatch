#!/bin/bash
# me112: is the menu weak at 100k because it is UNDERTRAINED, or because the architectures
# are worse? Smoke first, then the real ladder.
#
# WHAT THE NUMBERS SAY SO FAR. Every mx99 menu member stops at a median of 60 epochs --
# 44-80 at 10k, 30k AND 100k, i.e. the budget does not scale with the dataset at all --
# while the tuned LegNet it loses to runs e500 at 100k and e300_wd05 at 300k. The mixing
# curve then shows the stack giving menu members ZERO weight at 100k. An eightfold
# difference in training budget is a more likely explanation than twenty architectures all
# being bad, and "the long recipe fixes non-LegNet quality" is already on record (Nov 3).
#
# THE CATCH, which is why this is a ladder and not one run: members stop at ~60 under
# patience 16, so they had genuinely stopped improving on validation. Raising the cap alone
# would change nothing. The schedule has to change with it -- AL_ONECYCLE_FULL makes the
# one-cycle span the full horizon instead of a truncated one -- and that is the actual
# hypothesis: the menu converges early because its schedule is short, not because it has
# converged to the best this architecture can do.
#
# SMOKE (ME_SMOKE=1) trains one member at a tiny budget and checks the override actually
# reached the trainer, because a knob that is read from an env var on a path the menu does
# not take would silently leave the recipe unchanged and cost a day to notice.
#SBATCH --job-name=me112
#SBATCH --partition=gpuq
#SBATCH --account=cshlsbs
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/me112_%A_%a.log
set -euo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
cd "$REPO"
export PYTHONPATH="$PWD:$PWD/experiments"
export MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp HP_ALLOW_UNSTAMPED=1
mkdir -p "$KOO/logs" "$KOO/outputs/me112" /tmp/$USER/mpl /tmp/$USER/tmp

if [ "${ME_SMOKE:-0}" = "1" ]; then
  D=10000; EP=25; K=1; TAG="smoke_d${D}_ep${EP}"
else
  EPOCHS=(200 500)
  D=${ME_D:-100000}
  EP=${EPOCHS[$SLURM_ARRAY_TASK_ID]}
  K=${ME_K:-8}
  TAG="d${D}_ep${EP}_k${K}"
fi
OUT="$KOO/outputs/me112/${TAG}"
POOL="$REPO/outputs/grid_pools/k562_nested/genomic_d${D}.npz"
[ -f "$POOL" ] || { echo "me112: no pool $POOL"; exit 1; }

# The horizon AND the schedule. Patience is raised past the horizon so early stopping
# cannot quietly reimpose the 60-epoch budget this job exists to lift.
export AL_FIXED_EPOCHS="$EP"
export AL_ONECYCLE_FULL=1
PAT=$(( EP + 10 ))
echo "me112 $TAG: D=$D K=$K AL_FIXED_EPOCHS=$EP AL_ONECYCLE_FULL=1 patience=$PAT"

.venv/bin/python -m albench.cli menu train \
  --pool "$POOL" --out "$OUT" --size "$D" --k "$K" --patience "$PAT"

# Verify the recipe that actually ran, rather than the one that was requested.
.venv/bin/python - "$OUT" "$EP" <<'PY'
import json, sys
import numpy as np
out, want = sys.argv[1], int(sys.argv[2])
e = json.load(open(f"{out}/ensemble.json"))
eps = [m["epochs"] for m in e["members"]]
print(f"  members={len(eps)} epochs min={min(eps)} median={int(np.median(eps))} max={max(eps)} (asked {want})")
print(f"  val_r per member: {['%.4f' % m['val_r'] for m in e['members']]}")
print(f"  val_r_ensemble={e['val_r_ensemble']:.4f}")
if max(eps) <= 85:
    raise SystemExit(
        f"me112: members still stopped at <=85 epochs despite AL_FIXED_EPOCHS={want} -- "
        "the override did not reach the menu trainer; do not spend the full ladder on this."
    )
PY
echo "me112 $TAG done"
