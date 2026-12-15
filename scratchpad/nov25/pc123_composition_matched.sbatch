#!/bin/bash
# pc123: is the pool-size effect anything other than a composition change?
#
# ps119 showed the endpoint trade-off moving with pool size -- genomic flat past 1.8M, designed
# still improving at 10M. The composition audit says why. The pool is an exact 1/6 mixture at
# every prefix and the random rule selects 16.7% of each at every size, but the epistemic rule
# does not: `random` rises from 26.0% of the chosen batch to 45.7% while the three
# genome-derived reservoirs fall from 45,000 rows to 17,850. Uncertainty selection is a tail
# search, a bigger pool reaches further into each reservoir's tail, and `random` has the
# heaviest tail relative to a genomic seed set. So "more candidates" and "a different mixture"
# are confounded in every rung of that ladder.
#
# This separates them. Each cell is a 600,000-candidate pool -- the SMALLEST rung -- whose
# composition is set to the mixture the 10M rung actually selected. If the result matches 10M,
# pool size buys nothing that composition does not, and the final design should set the
# mixture directly instead of paying for 10M candidates. If 10M still wins, depth within a
# reservoir matters on its own and the size is worth buying.
#
# The quota is on the CANDIDATES, not the selection: the rule still chooses freely, it is only
# offered a differently-stocked shelf. Quota'ing the selection instead would answer a
# different question (whether the rule's own preference is the problem) and is the natural
# follow-up if this one comes back ambiguous.
#SBATCH --job-name=pc123
#SBATCH --partition=gpuq
#SBATCH --account=cshlsbs
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G   # measured: same shape as the pm125 cells
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/pc123_%A_%a.log
set -euo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
cd "$REPO"
export PYTHONPATH="$PWD:$PWD/experiments" ALBENCH_REPO="$REPO"
export ALBENCH_EVAL_MULTICELL="$KOO/eval_multicell"
export MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp HP_ALLOW_UNSTAMPED=1
mkdir -p "$KOO/logs" "$KOO/outputs/pc123" /tmp/$USER/mpl /tmp/$USER/tmp

REP=$(( SLURM_ARRAY_TASK_ID + 1 ))
SEED=300000; STEP=150000; N=450000; SZ=600000
TAG="rep${REP}_match10m"
BIG="$KOO/pools/big10M_rep${REP}.npz"
[ -f "$BIG" ] || { echo "pc123: pool missing: $BIG"; exit 1; }

# The mixture the 10M rung's epistemic rule actually chose, measured over three replicates.
SLICE="$KOO/pools/match10m_rep${REP}.npz"
if [ ! -f "$SLICE" ]; then
  .venv/bin/python - "$BIG" "$SEED" "$SZ" "$SLICE" <<'PY'
import sys
import numpy as np
big, seed_n, sz, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
# Measured in the ps119 selections at the 10,000,000 rung, mean of three replicates.
TARGET = {"random": 0.457, "motif_shared_core": 0.290, "motif_ct_enriched": 0.133,
          "zoonomia_orthologs": 0.042, "evoaug_paper2023": 0.039, "mutagenesis": 0.038}
z = np.load(big, allow_pickle=True)
s = np.asarray(z["sequences"], dtype=object)
y = np.asarray(z["oracle_labels"], np.float32)
src = np.asarray(z["source"], dtype=object)
cand = np.arange(seed_n, len(s))
rng = np.random.default_rng(1230 + seed_n % 7)
take = [np.arange(seed_n)]
for name, frac in sorted(TARGET.items()):
    want = int(round(frac * sz))
    have = cand[src[cand] == name]
    if len(have) < want:
        raise SystemExit(f"pc123: {name} holds {len(have):,}, short of the {want:,} the mixture needs")
    # A PREFIX of each source, not a random draw: the ps119 rungs are prefixes too, so the
    # candidates here are ones those rungs also saw, and the only difference is how many of
    # each. A fresh draw would add a second changed thing.
    take.append(have[:want])
idx = np.concatenate(take)
import collections
c = collections.Counter(src[idx[seed_n:]])
n = len(idx) - seed_n
print(f"candidates {n:,}: " + "  ".join(f"{k}:{100 * v / n:.1f}%" for k, v in sorted(c.items())))
np.savez_compressed(out, sequences=s[idx], oracle_labels=y[idx], source=src[idx],
                    strategy=str(z.get("strategy", "")), seed=int(z["seed"]),
                    oracle_id="oracle_v3")
print(f"wrote {out}: {len(idx):,} rows ({seed_n:,} labelled seed)")
PY
fi

NEXT="$KOO/pools/sel_pc123_${TAG}_d${N}.npz"
if [ ! -f "$NEXT" ]; then
  .venv/bin/python -m albench.acquisition.run_al \
    --pool "$SLICE" --seed-size "$SEED" --cap "$SZ" \
    --bank "$KOO/outputs/pb89/pilotA/bench38_ln_e300_wd05_300k_c20" \
    --method epistemic --select "$STEP" --seed 0 --out "$NEXT"
fi
# The point of the cell is the shelf it was offered, so confirm the shelf rather than trust it.
.venv/bin/python - "$NEXT" "$SLICE" "$SEED" <<'PY'
import collections, json, sys
import numpy as np
m = json.load(open(sys.argv[1].replace(".npz", "_meta.json")))
z = np.load(sys.argv[2], allow_pickle=True)
seed_n = int(sys.argv[3])
src = np.asarray(z["source"], dtype=object)[seed_n:]
c = collections.Counter(src)
if abs(100 * c["random"] / len(src) - 45.7) > 0.5:
    raise SystemExit(f"pc123: pool is {100 * c['random'] / len(src):.1f}% random, not the 45.7% intended")
got = m.get("candidates_scored")
if got is not None and got < len(src) * 0.999:
    raise SystemExit(f"pc123: scored {got:,} of {len(src):,}")
print(f"pc123: verified {got:,} candidates, mixture " +
      "  ".join(f"{k}:{100 * v / len(src):.1f}" for k, v in sorted(c.items())))
# What the rule chose FROM that shelf, which is the number to compare against ps119.
sel = np.asarray(np.load(sys.argv[1], allow_pickle=True)["source"], dtype=object)[seed_n:]
cs = collections.Counter(sel)
print("pc123: selected " + "  ".join(f"{k}:{100 * v / len(sel):.1f}" for k, v in sorted(cs.items())))
PY

LAB="$KOO/pools/lab_pc123_${TAG}_d${N}.npz"
if [ ! -f "$LAB" ]; then
  .venv/bin/python scripts/label_pool_multicell.py label \
    --in "$NEXT" --outdir "$KOO/pools" --cells k562 --mode ensemble
  .venv/bin/python - "$NEXT" "$KOO/pools/$(basename "$NEXT" .npz).multicell.npz" "$LAB" <<'PY'
import sys
import numpy as np
sel, lab, out = sys.argv[1:4]
r, z = np.load(sel, allow_pickle=True), np.load(lab, allow_pickle=True)
y = np.asarray(z["k562_label"], np.float32)
s = np.asarray(r["sequences"], dtype=object)
seed_y = np.asarray(r["oracle_labels"], np.float32)
y = np.where(np.isfinite(seed_y), seed_y, y)
if not np.isfinite(y).all():
    raise SystemExit("pc123: labels still non-finite after relabelling")
np.savez_compressed(out, sequences=s, oracle_labels=y, oracle_id=np.array("oracle_v3"),
                    strategy=str(r["strategy"]), seed=int(r["seed"]))
print(f"wrote {out}: {len(s):,} rows, all labelled")
PY
fi

# Same recipe and the same three training seeds as ps119, so the comparison is the pool alone.
.venv/bin/python scripts/program_oct22/bench33_legnet.py \
  --D "$N" --cfg e300_wd05 --seeds "0=123${REP}001,1=123${REP}002,2=123${REP}003" \
  --ctx 20 --save-weights --pool "$LAB" --out-root "$KOO/outputs/pc123/${TAG}"
echo "pc123 $TAG done"
