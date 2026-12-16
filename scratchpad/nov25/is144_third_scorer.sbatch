#!/bin/bash
# is144: split the ISE loss into overshoot and architecture.
#
# is141 measured guide (LegNet) against oracle (AlphaGenome) and found the gap grows sharply
# with optimisation pressure -- +1.427 at 3000 steps, with rank agreement falling to -0.165.
# But that single comparison mixes two different things:
#
#   OVERSHOOT      the guide fooling itself. Optimising against a model finds its errors, so
#                  its own score rises faster than the sequence's real activity.
#   ARCHITECTURE   two honest models disagreeing. A LegNet and a conv-transformer read a
#                  sequence differently even where neither is being gamed.
#
# They call for opposite fixes. Overshoot is cured by stopping the design loop earlier or
# calibrating its score; an architecture gap is cured by guiding with the oracle's own family,
# which is the "AG guiding, LegNet scoring" direction the question asks for and which would be
# real work to build. Spending that work before knowing which dominates would be a guess.
#
# The separation needs one more scorer: a bank of the SAME architecture as the guide but
# trained on different seeds, which is not being gamed because the designs were never
# optimised against it.
#
#   guide - independent  = overshoot      (same architecture, so no architecture term)
#   independent - oracle = architecture   (neither gamed, so no overshoot term)
#
# No new designs are generated: is141's are reused, so this is three forward passes.
#SBATCH --job-name=is144
#SBATCH --partition=gpuq
#SBATCH --account=cshlsbs
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/is144_%j.log
set -euo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
cd "$REPO"
export PYTHONPATH="$PWD:$PWD/experiments" ALBENCH_REPO="$REPO"
export MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp HP_ALLOW_UNSTAMPED=1
mkdir -p "$KOO/logs" /tmp/$USER/mpl /tmp/$USER/tmp

GUIDE="$KOO/outputs/pb89/pilotA/bench38_ln_e300_wd05_300k_c20"
.venv/bin/python - "$KOO" "$GUIDE" <<'PY'
import glob, json, os, sys
import numpy as np
KOO, guide = sys.argv[1], sys.argv[2]
from albench.acquisition.legnet_bank import LegNetBank

# An INDEPENDENT bank: same architecture family as the guide, different seeds, and crucially
# never used to steer these designs. pb89 trained pilots A/B/C on the SAME genomic 300k under
# the SAME recipe with deliberately disjoint seed triples, which is exactly this comparison:
# guide is pilotA, so pilotB differs from it by seed alone and by nothing else. (me132 is not
# a candidate -- bench33 writes npz and _meta.json, never checkpoints, so a bank cannot be
# loaded from it at all.)
cands = [d for d in (f"{KOO}/outputs/pb89/pilotB/bench38_ln_e300_wd05_300k_c20",
                     f"{KOO}/outputs/pb89/pilotC/bench38_ln_e300_wd05_300k_c20")
         if glob.glob(f"{d}/*.pt")]
if not cands:
    raise SystemExit("is144: pb89 pilotB/pilotC have no checkpoints; the independent bank must train first")
indep = cands[0]
print(f"independent bank: {indep} ({len(glob.glob(f'{indep}/*.pt'))} members)")
gb, ib = LegNetBank(guide), LegNetBank(indep)

print(f"\n{'design set':<26}{'guide':>8}{'indep':>8}{'oracle':>8}"
      f"{'overshoot':>11}{'architecture':>14}")
rows = []
for d in sorted(glob.glob(f"{KOO}/outputs/is141/*")):
    f = os.path.join(d, "designs.multicell.npz")
    if not os.path.exists(f):
        continue
    z = np.load(f, allow_pickle=True)
    seqs = [str(s) for s in z["sequences"]]
    oracle = np.asarray(z["k562_label"], float)
    g = np.asarray(gb.predict(seqs), float)
    i = np.asarray(ib.predict(seqs), float)
    over, arch = float(g.mean() - i.mean()), float(i.mean() - oracle.mean())
    rows.append((os.path.basename(d), over, arch))
    print(f"{os.path.basename(d):<26}{g.mean():>8.3f}{i.mean():>8.3f}{oracle.mean():>8.3f}"
          f"{over:>11.3f}{arch:>14.3f}")
if rows:
    o = float(np.mean([r[1] for r in rows])); a = float(np.mean([r[2] for r in rows]))
    print(f"\nmean overshoot {o:+.3f}, mean architecture {a:+.3f}")
    # The whole point: which one to spend effort on.
    if abs(o) > 2 * abs(a):
        print("  OVERSHOOT dominates -- a different guide architecture will not help;")
        print("  cap the optimisation pressure or calibrate the guide's score instead.")
    elif abs(a) > 2 * abs(o):
        print("  ARCHITECTURE dominates -- guiding with the oracle's own family is worth building.")
    else:
        print("  neither dominates; both fixes are worth their cost and neither alone suffices.")
    json.dump({"per_set": rows, "overshoot": o, "architecture": a},
              open(f"{KOO}/outputs/is144_decomposition.json", "w"), indent=1)
PY
echo "is144 done"
