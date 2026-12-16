#!/bin/bash
# ds145: how to design sequences that are actually active, not just scored as active.
#
# is141 established the problem: optimising a guide harder raises the guide's score and
# LOWERS agreement with the oracle, until at 3000 steps the ranking inverts (r = -0.165).
# Every design arm so far reports the guide's score, which is the number we now know is
# the one being gamed.
#
# The question is what to DO about it, and we are in the unusual position of being able to
# answer it before spending any oligos: the oracle is available, so for a design we can see
# both what the guide believed and what the sequence is really worth. The endpoint here is
# therefore the ORACLE activity of the designs -- the thing a wet-lab round would measure --
# and the guide's score is only diagnostic.
#
# Two fixes are tested, one in generation and one in selection, because they cost very
# different amounts and we should know whether the cheap one suffices:
#
#   GENERATION  guide_members: gaming one model is easy, gaming a dozen that disagree is
#               harder, so a wider guide should overshoot less at the same pressure. Crossed
#               with n_steps, since the fix only matters where the overshoot is.
#
#   SELECTION   pessimism: keep designs the guide ensemble AGREES about, ranking on
#               mean - k*sd rather than mean. This is free -- it reuses the designs already
#               generated -- so if it recovers most of the loss, the generation-side fix is
#               not worth paying for.
#
# A wet-lab round cannot see the oracle, so any rule that wins here must be computable from
# the guide alone. Both of these are: members and spread are properties of the guide.
#SBATCH --job-name=ds145
#SBATCH --partition=gpuq
#SBATCH --account=cshlsbs
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/ds145_%A_%a.log
set -euo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
cd "$REPO"
export PYTHONPATH="$PWD:$PWD/experiments" ALBENCH_REPO="$REPO"
export MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp HP_ALLOW_UNSTAMPED=1
mkdir -p "$KOO/logs" "$KOO/outputs/ds145" /tmp/$USER/mpl /tmp/$USER/tmp

# guide_members is a SLICE of the bank (list(models)[:k]), so it caps silently at however
# many seeds exist. The only 300k bank has three, so the levels are 1/2/3 -- asking for 12
# would have produced three identical cells labelled as different ones. A wider bank is
# training (ds146); rerun at 1/4/12 when it lands.
MEMB=(1 1 1 2 2 2 3 3 3)
STEP=(300 1000 3000 300 1000 3000 300 1000 3000)
i=$SLURM_ARRAY_TASK_ID
M=${MEMB[$i]}; NS=${STEP[$i]}
TAG="fsp_m${M}_s${NS}"
GUIDE="$KOO/outputs/pb89/pilotA/bench38_ln_e300_wd05_300k_c20"
[ -d "$GUIDE" ] || { echo "ds145: no guide bank at $GUIDE"; exit 1; }
OUT="$KOO/outputs/ds145/$TAG"; mkdir -p "$OUT"
echo "ds145 $TAG: fastseqprop, $M guide members, $NS steps"

SEQ="$OUT/designs.npz"
if [ ! -f "$SEQ" ]; then
  .venv/bin/python scripts/build_pool.py --strategy fastseqprop --size 4000 \
    --generation-seed 145 --guide-model "$GUIDE" \
    --set "n_steps=${NS}" --set "guide_members=${M}" --out-dir "$OUT"
  f=$(ls -t "$OUT"/*.npz 2>/dev/null | head -1)
  [ -n "$f" ] && [ "$f" != "$SEQ" ] && cp "$f" "$SEQ"
fi
[ -f "$SEQ" ] || { echo "ds145: build_pool wrote no pool"; exit 1; }

if [ ! -f "$OUT/designs.multicell.npz" ]; then
  .venv/bin/python scripts/label_pool_multicell.py label \
    --in "$SEQ" --outdir "$OUT" --cells k562 --mode ensemble
fi

.venv/bin/python - "$OUT" "$GUIDE" "$M" "$NS" <<'PY'
import json, os, sys
import numpy as np
from albench.acquisition.legnet_bank import LegNetBank

OUT, guide, M, NS = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
z = np.load(f"{OUT}/designs.multicell.npz", allow_pickle=True)
seqs = [str(s) for s in z["sequences"]]
oracle = np.asarray(z["k562_label"], float)

# Per-member guide predictions: the mean is what the design was optimised against, the
# spread is the only honest signal of where the ensemble is extrapolating.
bank = LegNetBank(guide)
P = np.asarray(bank._member_predictions(seqs), float)  # (members, n)
if P.ndim == 1:
    P = P[None, :]
gmean, gsd = P.mean(0), P.std(0)

res = {"guide_members": M, "n_steps": NS, "n": len(seqs),
       "guide_mean": float(gmean.mean()), "oracle_mean": float(oracle.mean()),
       "overshoot": float(gmean.mean() - oracle.mean()),
       "rank_r": float(np.corrcoef(gmean, oracle)[0, 1])}

# The selection fix, costed against the generation fix: take the top 10% by mean - k*sd and
# report what the ORACLE says they are worth. k=0 is today's rule, so the k>0 rows say what
# pessimism buys on designs that already exist.
top = max(1, len(seqs) // 10)
for k in (0.0, 0.5, 1.0, 2.0):
    idx = np.argsort(-(gmean - k * gsd))[:top]
    res[f"oracle_top10pct_k{k}"] = float(oracle[idx].mean())
best_k = max((0.0, 0.5, 1.0, 2.0), key=lambda k: res[f"oracle_top10pct_k{k}"])
res["best_k"] = best_k
res["pessimism_gain"] = res[f"oracle_top10pct_k{best_k}"] - res["oracle_top10pct_k0.0"]

print(f"\nguide members {M}, steps {NS}")
print(f"  guide {res['guide_mean']:.3f}  oracle {res['oracle_mean']:.3f}  "
      f"overshoot {res['overshoot']:+.3f}  rank r {res['rank_r']:+.3f}")
print("  oracle activity of the top 10%, selected on mean - k*sd:")
for k in (0.0, 0.5, 1.0, 2.0):
    mark = "  <- best" if k == best_k else ""
    print(f"    k={k:<4} {res[f'oracle_top10pct_k{k}']:.3f}{mark}")
print(f"  pessimism is worth {res['pessimism_gain']:+.3f} oracle activity, for free")
json.dump(res, open(f"{OUT}/calibration.json", "w"), indent=1)
PY
echo "ds145 done"
