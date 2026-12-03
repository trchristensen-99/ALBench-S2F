#!/bin/bash
# pr116: the pool-size ladder with INDEPENDENT pools, out to 10M candidates.
#
# Two gaps this closes before the main start-from-300k run.
#
# (1) Pool-construction variance is unmeasured. The three pilots vary the bank's weights, the
#     selection and the training seed, but every arm so far has drawn from ONE union build.
#     So a result could be a property of that build rather than of the strategy, and the
#     motif signature in particular has no replicate at all. Three generation seeds fix that.
#
# (2) The ladder stops at 1.8M because every pool was labelled up front. Nothing reads
#     candidate labels, so that cost bought nothing: 10M would be ~9 hours of oracle time per
#     cell to label rows that are discarded for 98.5% of the pool. run_al now accepts an
#     unlabelled pool and only the chosen 150,000 are labelled, which is ~8 minutes.
#
# Sizes are PREFIXES of one 10M pool per replicate, interleaved round-robin across the six
# reservoirs, so a bigger rung strictly contains the smaller ones and carries the same
# mixture -- the comparison varies only how much there was to choose from.
#SBATCH --job-name=pr116
#SBATCH --partition=gpuq
#SBATCH --account=cshlsbs
#SBATCH --cpus-per-task=16
#SBATCH --mem=400G
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/pr116_%A_%a.log
set -euo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
cd "$REPO"
export PYTHONPATH="$PWD:$PWD/experiments" ALBENCH_REPO="$REPO"
export MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp HP_ALLOW_UNSTAMPED=1
mkdir -p "$KOO/logs" "$KOO/pools" /tmp/$USER/mpl /tmp/$USER/tmp

REP=$(( SLURM_ARRAY_TASK_ID + 1 ))
SEED_POOL="$REPO/outputs/grid_pools/k562_nested/genomic_d300000.npz"
BIG="$KOO/pools/big10M_rep${REP}.npz"
N=10000000

[ -f "$SEED_POOL" ] || { echo "pr116: seed pool missing: $SEED_POOL"; exit 1; }
if [ ! -f "$BIG" ]; then
  echo "pr116 rep${REP}: generating ${N} candidates from 6 reservoirs (generation seed family ${REP})"
  .venv/bin/python "$KOO/bin/build_big_pool.py" \
    --seed-pool "$SEED_POOL" --n "$N" --rep "$REP" --out "$BIG"
fi

# Confirm what was actually built rather than trusting the generator: the seed prefix must
# be byte-identical to the corpus trained on so far, or the "new" sequences are not new.
.venv/bin/python - "$SEED_POOL" "$BIG" <<'PY'
import sys
import numpy as np
a = np.load(sys.argv[1], allow_pickle=True)["sequences"].astype(str)
b = np.load(sys.argv[2], allow_pickle=True)
s = b["sequences"].astype(str)
if not np.array_equal(a, s[: len(a)]):
    raise SystemExit("pr116: the pool's seed prefix is not the seed corpus")
y = np.asarray(b["oracle_labels"], float)
assert np.isfinite(y[: len(a)]).all(), "seed labels must be real"
assert not np.isfinite(y[len(a):]).any(), "candidates must be unlabelled"
print(f"verified: {len(a):,} labelled seed + {len(s) - len(a):,} unlabelled candidates, prefix exact")
PY
echo "pr116 rep${REP} pool ready: $BIG"
