#!/bin/bash
# pm124: composition and size as two separate variables, crossed with the acquisition rule.
#
# ps119 confounded them. Its pools were always an equal six-way mixture, so the only way to
# offer the rule more candidates was to offer it more of all six -- and because uncertainty
# selection is a tail search, a bigger pool reached further into each reservoir's tail and
# quietly re-weighted what got chosen (random 26.0% -> 45.7% of the batch, the three
# genome-derived reservoirs 45,000 -> 17,850 rows). "Pool size" was acting as a mixture dial.
#
# Here the two are set independently: --sources fixes WHAT is on offer, --size fixes HOW MUCH,
# and the cells cross them. Candidates at a given composition are prefixes, so a larger size
# contains the smaller one and two compositions share their common sources.
#
# The `random` rule is the control that makes the design readable. It selects proportionally,
# so at fixed composition its result must not move with size -- confirmed directly: it picks
# 16.7% of each source at every pool size, to the first decimal. Any size effect it DOES show
# is noise, and that is the yardstick for reading the epistemic arm.
#
# Stage A: 6 singletons + the equal union, so main effects come first. Leave-one-out cells
# (the marginal contribution of each reservoir IN a mixture, which is what a mixture
# deliverable actually needs) and the other rules follow once this has measured the per-cell
# cost -- fanning out 60+ cells on an estimated wall time is how an arm gets the wrong budget.
#SBATCH --job-name=pm124
#SBATCH --partition=gpuq
#SBATCH --account=cshlsbs
#SBATCH --qos=slow_nice
#SBATCH --gres=gpu:1
#SBATCH --constraint=h100
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=1-00:00:00
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/pm124_%A_%a.log
set -euo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
cd "$REPO"
export PYTHONPATH="$PWD:$PWD/experiments" ALBENCH_REPO="$REPO"
export ALBENCH_EVAL_MULTICELL="$KOO/eval_multicell"
export MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp HP_ALLOW_UNSTAMPED=1
mkdir -p "$KOO/logs" "$KOO/outputs/pm124" /tmp/$USER/mpl /tmp/$USER/tmp

NAMES=(random motif_shared_core motif_ct_enriched evoaug_paper2023 mutagenesis zoonomia_orthologs union6)
ALL6=random,motif_shared_core,motif_ct_enriched,evoaug_paper2023,mutagenesis,zoonomia_orthologs
SIZES=(100000 300000 1000000)

i=$SLURM_ARRAY_TASK_ID
if [ "$i" -lt 21 ]; then
  RULE=epistemic; C=$(( i / 3 )); S=$(( i % 3 ))
else
  RULE=random;    C=$(( i - 21 )); S=1          # one size only: the rule is scale-free
fi
NAME=${NAMES[$C]}
SZ=${SIZES[$S]}
if [ "$NAME" = "union6" ]; then SRC=$ALL6; else SRC=$NAME; fi

SEEDN=30000; STEP=30000; N=60000
TAG="${NAME}_${SZ}_${RULE}"
BANKFILE="$KOO/outputs/pm124/bank_path.txt"
[ -f "$BANKFILE" ] || { echo "pm124: bank not built yet (pm124b)"; exit 1; }
BANK=$(cat "$BANKFILE")

POOL="$KOO/pools/pm124_${NAME}_${SZ}.npz"
if [ ! -f "$POOL" ]; then
  .venv/bin/python "$KOO/bin/build_mix_pool.py" --big "$KOO/pools/big10M_rep1.npz" \
    --seed-n "$SEEDN" --size "$SZ" --sources "$SRC" --out "$POOL"
fi

SEL="$KOO/pools/sel_pm124_${TAG}.npz"
if [ ! -f "$SEL" ]; then
  .venv/bin/python -m albench.acquisition.run_al \
    --pool "$POOL" --seed-size "$SEEDN" --cap "$SZ" --bank "$BANK" \
    --method "$RULE" --select "$STEP" --seed 0 --out "$SEL"
fi
# Both variables are stamped in the pool; confirm the cell got the ones its name claims.
.venv/bin/python - "$POOL" "$SEL" "$SRC" "$SZ" "$SEEDN" <<'PY'
import collections, json, sys
import numpy as np
pool, sel, src, sz, seed_n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
z = np.load(pool, allow_pickle=True)
if str(z["composition"]) != src or int(z["pool_size"]) != sz:
    raise SystemExit(f"pm124: pool is {z['composition']}@{z['pool_size']}, cell wants {src}@{sz}")
m = json.load(open(sel.replace(".npz", "_meta.json")))
got = m.get("candidates_scored")
if got is not None and got < sz * 0.999:
    raise SystemExit(f"pm124: scored {got:,} of {sz:,} -- this cell is mislabelled")
picked = np.asarray(np.load(sel, allow_pickle=True)["source"], dtype=object)[seed_n:]
c = collections.Counter(picked)
print(f"pm124: {got:,} scored; selected " +
      "  ".join(f"{k}:{100 * v / len(picked):.1f}" for k, v in sorted(c.items())))
PY

LAB="$KOO/pools/lab_pm124_${TAG}.npz"
if [ ! -f "$LAB" ]; then
  .venv/bin/python scripts/label_pool_multicell.py label \
    --in "$SEL" --outdir "$KOO/pools" --cells k562 --mode ensemble
  .venv/bin/python - "$SEL" "$KOO/pools/$(basename "$SEL" .npz).multicell.npz" "$LAB" <<'PY'
import sys
import numpy as np
sel, lab, out = sys.argv[1:4]
r, z = np.load(sel, allow_pickle=True), np.load(lab, allow_pickle=True)
seed_y = np.asarray(r["oracle_labels"], np.float32)
y = np.where(np.isfinite(seed_y), seed_y, np.asarray(z["k562_label"], np.float32))
if not np.isfinite(y).all():
    raise SystemExit("pm124: labels still non-finite after relabelling")
np.savez_compressed(out, sequences=np.asarray(r["sequences"], dtype=object), oracle_labels=y,
                    oracle_id=np.array("oracle_v3"), strategy=str(r["strategy"]), seed=int(r["seed"]))
print(f"wrote {out}: {len(y):,} rows, all labelled")
PY
fi

# D=60,000 sits between the tuned 30k and 100k rungs, which share 500 epochs; wd follows the
# nearer 30k rung. Every cell uses the same recipe and the same two training seeds, so the
# only things that differ across the grid are composition, size and rule.
.venv/bin/python scripts/program_oct22/bench33_legnet.py \
  --D "$N" --cfg e500_wd2 --seeds "0=124${SLURM_ARRAY_TASK_ID}01,1=124${SLURM_ARRAY_TASK_ID}02" \
  --ctx 20 --pool "$LAB" --out-root "$KOO/outputs/pm124/${TAG}"
echo "pm124 $TAG done"
