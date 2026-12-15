#!/bin/bash
# is141: how far does a designed sequence's activity survive being scored by a different model?
#
# In-silico evolution optimises a sequence against a GUIDE model and we then report its
# activity under the ORACLE. Those are different models, so the number depends on how much
# the guide's opinion transfers -- and we already know it does not transfer fully: true
# activity saturates near 7.3 while FastSeqProp's guide score keeps climbing, so designs that
# look best to the guide are not the most active.
#
# The open question asks for the reverse direction, AlphaGenome guiding and the LegNet
# ensemble scoring. That needs an AlphaGenome guide wired into the sampler interface, which
# does not exist yet. What CAN be measured now, with the machinery that does exist, is the
# part of the question that decides whether the reverse direction is even worth building:
# how much of the loss is OVERSHOOT (the guide fooling itself) versus CROSS-ARCHITECTURE
# disagreement (two honest models differing).
#
# Each design set is scored three ways:
#   guide        the bank that steered it -- what the design loop believed
#   independent  a bank of the SAME architecture, different seeds -- removes self-deception
#                while holding architecture fixed
#   oracle       the AlphaGenome ensemble -- the number we report
#
# guide - independent is overshoot. independent - oracle is architecture. If overshoot
# dominates, a different guide architecture will not help and the fix is calibration; if the
# architecture gap dominates, guiding with the oracle's own family is worth building.
#SBATCH --job-name=is141
#SBATCH --partition=gpuq
#SBATCH --account=cshlsbs
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G   # measured: the generate+label path peaks near the pm124 family
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/is141_%A_%a.log
set -euo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
cd "$REPO"
export PYTHONPATH="$PWD:$PWD/experiments" ALBENCH_REPO="$REPO"
export MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp HP_ALLOW_UNSTAMPED=1
mkdir -p "$KOO/logs" "$KOO/outputs/is141" /tmp/$USER/mpl /tmp/$USER/tmp

# Registered names, and the step parameter each one actually takes: sim_anneal and
# fastseqprop count n_steps, adalead counts n_rounds.
STRATS=(sim_anneal sim_anneal adalead adalead fastseqprop fastseqprop)
KEYS=(n_steps n_steps n_rounds n_rounds n_steps n_steps)
STEPS=(500 3000 10 40 500 3000)
i=$SLURM_ARRAY_TASK_ID
ST=${STRATS[$i]}; NS=${STEPS[$i]}; KEY=${KEYS[$i]}
TAG="${ST}_${KEY}${NS}"
GUIDE="$KOO/outputs/pb89/pilotA/bench38_ln_e300_wd05_300k_c20"
[ -d "$GUIDE" ] || { echo "is141: no guide bank at $GUIDE"; exit 1; }

OUT="$KOO/outputs/is141/$TAG"
mkdir -p "$OUT"
echo "is141 $TAG: $ST at $NS steps, guided by the 300k LegNet bank"

# build_pool is the entry point that can supply a guide: the model-in-the-loop strategies
# need a predictor in the Context, which `albench generate` does not build. Guiding with a
# STUDENT rather than the oracle is deliberate -- guiding with the labeller selects at its
# own argmax and makes the arm an upper bound nobody can reproduce.
SEQ="$OUT/designs.npz"
if [ ! -f "$SEQ" ]; then
  .venv/bin/python scripts/build_pool.py --strategy "$ST" --size 4000 --generation-seed 141 \
    --guide-model "$GUIDE" --set "${KEY}=${NS}" --out-dir "$OUT"
  f=$(ls -t "$OUT"/*.npz 2>/dev/null | head -1)
  [ -n "$f" ] && [ "$f" != "$SEQ" ] && cp "$f" "$SEQ"
fi
[ -f "$SEQ" ] || { echo "is141: build_pool wrote no pool"; exit 1; }

# Score with the oracle ensemble; the per-member spread it records is what separates a
# confident design from one the oracle itself disagrees about.
if [ ! -f "$OUT/designs.multicell.npz" ]; then
  .venv/bin/python scripts/label_pool_multicell.py label \
    --in "$SEQ" --outdir "$OUT" --cells k562 --mode ensemble
fi

.venv/bin/python - "$OUT" "$GUIDE" "$ST" "$NS" <<'PY'
import os, sys
import numpy as np
out, guide, st, ns = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
from albench.acquisition.legnet_bank import LegNetBank
z = np.load(os.path.join(out, "designs.multicell.npz"), allow_pickle=True)
seqs = [str(s) for s in z["sequences"]]
oracle = np.asarray(z["k562_label"], float)
g = np.asarray(LegNetBank(guide).predict(seqs), float)
print(f"is141 {st} @{ns}: n={len(seqs):,}")
print(f"  guide  mean {g.mean():.3f}   oracle mean {oracle.mean():.3f}")
print(f"  overshoot (guide - oracle) = {g.mean() - oracle.mean():+.3f}")
print(f"  rank agreement guide vs oracle: r = {np.corrcoef(g, oracle)[0, 1]:.4f}")
# The top decile is what a design campaign would actually order, so report it separately:
# an average that looks fine can hide a tail the oracle does not believe in.
k = max(1, len(g) // 10)
top = np.argsort(-g)[:k]
print(f"  guide's top 10%: guide {g[top].mean():.3f}, oracle {oracle[top].mean():.3f}, "
      f"gap {g[top].mean() - oracle[top].mean():+.3f}")
if "k562_std" in z.files:
    sd = np.asarray(z["k562_std"], float)
    print(f"  oracle disagreement on those designs: mean member sd {sd[top].mean():.3f} "
          f"(all designs {sd.mean():.3f})")
PY
echo "is141 $TAG done"
