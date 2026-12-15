#!/bin/bash
# ya133: measure what a frozen AlphaGenome encoder can actually do on yeast.
#
# The 0.6076 that condemned S1 was produced by a loop that decided when to stop from the loss
# of the LAST BATCH of each epoch -- a quantity that swings far more than the epoch-to-epoch
# improvement it was being compared against -- and that then returned whatever weights existed
# when patience ran out, with no restore. S1 halted near epoch 6 of a nominal 50 and handed
# back weights from no particular epoch. So 0.6076 is not a measurement of the encoder; it is
# a measurement of a broken stopping rule.
#
# Both defects are fixed and the horizon is now settable, so this re-measures it. The question
# is narrow and worth settling before any more is built on top: is ~0.61 the frozen encoder's
# ceiling, or was it an artefact? A materially higher number changes two things -- the honest
# floor the S2 decision is read against, and the quality of the warm start S2 begins from.
#
# S1 is head-only on cached embeddings, so these are cheap: no encoder backward pass, and the
# sweep is over the horizon and the head's learning rate, which are the only two knobs that
# were ever in play.
#SBATCH --job-name=ya133
#SBATCH --partition=gpuq
#SBATCH --account=cshlsbs
#SBATCH --cpus-per-task=8
#SBATCH --mem=190G   # measured: peak 116.3G (same S1 path)
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/ya133_%A_%a.log
set -euo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
cd "$REPO"
export PYTHONPATH="$PWD:$PWD/experiments" ALBENCH_REPO="$REPO"
export MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp
mkdir -p "$KOO/logs" "$KOO/outputs/ya133" /tmp/$USER/mpl /tmp/$USER/tmp

# The first cell reproduces the old setting (50 epochs, patience 5) under the FIXED stopping
# rule. That separates "the rule was broken" from "the horizon was too short": if it alone
# recovers most of the gap, the horizon was never the problem.
# The first sweep's best was lr=3e-3 at 100 epochs -- the TOP of the range tested, which is
# a boundary solution and means the optimum sits above where it looked. These extend the
# ladder by two more orders of magnitude and give the high rates a long horizon, since a
# higher rate converges sooner but can also need the room to settle.
LRS=(1e-2 3e-2 1e-1 1e-2 3e-2 1e-2)
EPS=(100  100  100  400  400  800)
PATS=(20  20   20   40   40   60)
i=$SLURM_ARRAY_TASK_ID
LR=${LRS[$i]}; EP=${EPS[$i]}; PAT=${PATS[$i]}

echo "ya133 cell $i: lr=$LR epochs=$EP patience=$PAT (fold 0)"
.venv/bin/python experiments/train_ag_yeast_s1_oracle.py \
  --fold-id 0 --lr "$LR" --epochs "$EP" --patience "$PAT" \
  --out-dir "$KOO/outputs/ya133"

# Report where it stopped as well as what it scored: a cell that ran its full horizon is
# still improving and its number is a lower bound, which reads very differently from one
# that converged.
.venv/bin/python - "$KOO/outputs/ya133" "$LR" "$EP" "$PAT" <<'PY'
import glob, json, sys
root, lr, ep, pat = sys.argv[1:5]
hits = sorted(glob.glob(f"{root}/fold_0_s1_lr{lr}_ep{ep}_pat{pat}/metrics.json"))
if not hits:
    raise SystemExit("ya133: no metrics.json written")
j = json.load(open(hits[0]))
r = (j.get("dream_test") or {}).get("pearson")
print(f"ya133 lr={lr} epochs={ep} patience={pat}: dream_test r = {r}  "
      f"({j.get('train_minutes')} min on {j.get('train_n'):,} rows)")
PY
echo "ya133 cell $i done"
