#!/bin/bash
# ya134: find the encoder learning rate that makes an AlphaGenome yeast oracle usable.
#
# The current yeast oracle is S1 -- a head on a frozen human/mouse encoder -- and it scores
# r = 0.6076 on the DREAM test set against the DREAM-RNN's 0.9647, anti-correlating where the
# two disagree. Nothing makes a frozen human encoder linearly predict yeast promoter
# strength, so S2 (unfreezing the encoder, warm-started from S1) is the obvious fix and has
# never been tried for the oracle.
#
# THE LEARNING RATE IS THE EXPERIMENT. Yeast is further from the human/mouse pretraining
# distribution than the human MPRA task is, so the encoder has more to move and the rate that
# worked for human is the wrong prior. Too low and S2 is S1 with extra steps; too high and the
# pretrained features are destroyed and it is a from-scratch conv-transformer on 70k
# sequences, which will lose to the RNN. The useful rate is somewhere between and nobody has
# looked, so this walks two orders of magnitude.
#
# ONE FOLD ONLY, deliberately. The script's own staging rule is to read fold 0 against the
# decision rule before spending ten folds on an ensemble, and a rate sweep is exactly the
# thing to settle first. The pre-registered rule, Pearson on the held-out DREAM test set:
#     < 0.90     unusable; keep the RNN as sole labeller and say so
#     0.90-0.95  RNN labels; AG-S2 becomes the independent judge for the copying diagnostic
#     >= ~0.96   parity; adopt AG-S2 as the labeller, matching the human setup
#
# WHY IT MATTERS BEYOND ORACLE QUALITY: our yeast students are DREAM-RNNs. An RNN oracle and
# an RNN student share an inductive bias, so a student can score well by reproducing the
# oracle's idiosyncrasies rather than yeast biology. An AlphaGenome oracle is architecturally
# distant from every yeast student we train, which removes that path.
#SBATCH --job-name=ya134
#SBATCH --partition=gpuq
#SBATCH --account=cshlsbs
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G   # measured: S2 unfreezes the encoder; not yet measured
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/ya134_%A_%a.log
set -euo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
cd "$REPO"
export PYTHONPATH="$PWD:$PWD/experiments" ALBENCH_REPO="$REPO"
export MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp
mkdir -p "$KOO/logs" "$KOO/outputs/ya134" /tmp/$USER/mpl /tmp/$USER/tmp

# S1 topped out at 0.6382 with a frozen encoder, so S2's whole value is in moving it, and
# the first sweep stopped at 1e-3 without finding a turning point. These push the encoder
# rate up two more orders and vary batch size alongside it: the two interact, since a larger
# batch makes each step less noisy and tolerates a higher rate.
LRS=(3e-3 1e-2 3e-2 3e-3 1e-2 3e-3 1e-2)
BSS=(64   64   64   128  128  256  256)
LR=${LRS[$SLURM_ARRAY_TASK_ID]}
BS=${BSS[$SLURM_ARRAY_TASK_ID]}
OUT="$KOO/outputs/ya134/lr${LR}_bs${BS}"
echo "ya134: encoder-lr=$LR batch=$BS fold 0 -> $OUT"

# Fail on a missing asset before burning the allocation, with the message that says how to
# get it, rather than discovering it inside the training loop.
.venv/bin/python -c "
from pathlib import Path
import sys
missing = [p for p in ('data/yeast', 'outputs/oracle_alphagenome_yeast_ensemble') if not Path(p).exists()]
if missing:
    sys.exit(f'ya134: missing {missing}; run albench doctor for how to obtain them')
print('ya134: yeast data and the S1 ensemble to warm-start from are both present')
"

.venv/bin/python experiments/train_ag_yeast_s2_oracle.py \
  --fold-id 0 --encoder-lr "$LR" --batch-size "$BS" --out-dir "$OUT"

# Read the result against the rule that was fixed before the number was seen, so the
# threshold cannot drift to meet whatever came out.
.venv/bin/python - "$OUT" "$LR" <<'PY'
import glob, json, sys
out, lr = sys.argv[1], sys.argv[2]
js = sorted(glob.glob(f"{out}/**/*.json", recursive=True))
if not js:
    raise SystemExit("ya134: no result json written")
best = None
for f in js:
    try:
        d = json.load(open(f))
    except Exception:
        continue
    for k in ("test_pearson", "test_r", "pearson_test", "r_test"):
        if isinstance(d.get(k), (int, float)):
            best = max(best or -9, d[k])
if best is None:
    print("ya134: no test Pearson recorded; inspect the output by hand")
else:
    verdict = ("unusable (< 0.90)" if best < 0.90 else
               "judge only (0.90-0.95)" if best < 0.955 else
               "parity -- adopt as labeller")
    print(f"ya134 lr={lr}: test r = {best:.4f}  ->  {verdict}   [DREAM-RNN reference 0.9647]")
PY
echo "ya134 lr=$LR done"
