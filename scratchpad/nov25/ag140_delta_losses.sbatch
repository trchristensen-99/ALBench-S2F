#!/bin/bash
# ag140: the two auxiliary delta losses, tested on the student before the oracle.
#
# The question is how to set up an AlphaGenome multitask oracle -- two heads, a loss on
# perturbation deltas, a loss on cell-type effects. Testing that on the oracle first would be
# the wrong order: a new oracle is oracle_v4, and adopting one means relabelling every pool
# and every eval set, which invalidates every result above it. The same two loss terms can be
# measured on the LegNet student for a fraction of the cost, on the same data, and a term
# that does nothing there is not worth rebuilding the oracle for.
#
# sv121 established the first term: a ref/alt delta loss at weight 1 is worth about +0.008
# and weight 3 hurts. The BETWEEN-CELL part of that delta -- does the model get K562 minus
# HepG2 right -- has never been given a weight at all, and it is the half the design
# objective actually needs, since a sequence that is active everywhere is not cell-specific.
#
# Crossed with heads-mode so the two are not confounded: plus_diff already trains a third
# output on the cell difference, so a cell-delta LOSS on top of it may be redundant rather
# than additive, and the shared head is the control that says which.
#SBATCH --job-name=ag140
#SBATCH --partition=gpuq
#SBATCH --account=cshlsbs
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G   # measured: the pm124-family peak is 22G
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/ag140_%A_%a.log
set -euo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
cd "$REPO"
export PYTHONPATH="$PWD:$PWD/experiments" ALBENCH_REPO="$REPO"
export ALBENCH_EVAL_MULTICELL="$KOO/eval_multicell"
export MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp HP_ALLOW_UNSTAMPED=1
mkdir -p "$KOO/logs" "$KOO/outputs/ag140" /tmp/$USER/mpl /tmp/$USER/tmp

PAIRS="$KOO/pools/snv_pairs_train.npz"
# Written by rl142: the same rows, labelled in BOTH cells in one oracle pass.
POOL="$KOO/pools/dual/sel_pm124_union6_300000_epistemic.multicell.npz"
for f in "$PAIRS" "$POOL"; do
  [ -f "$f" ] || { echo "ag140: missing $f (rl142 writes the dual-cell pool)"; exit 1; }
done
# The between-cell term is the axis under test, so refuse to run without its target rather
# than train eight cells that silently optimise nothing.
.venv/bin/python -c "
import numpy as np, sys
z = np.load('$POOL', allow_pickle=True)
if 'hepg2_label' not in z.files:
    sys.exit('ag140: pool has no hepg2_label; the cell-delta loss has no target')
"

# snv_weight 1 is sv121's answer for the within-cell term; the axis under test is the
# between-cell weight, with 0 as its own control.
CELLW=(0 0.5 1 2 0 0.5 1 2)
MODES=(plus_diff plus_diff plus_diff plus_diff shared shared shared shared)
i=$SLURM_ARRAY_TASK_ID
CW=${CELLW[$i]}; MODE=${MODES[$i]}
TAG="cw${CW}_${MODE}"
echo "ag140 $TAG: snv-weight 1, snv-cell-weight $CW, heads $MODE"

.venv/bin/python scratchpad/nov25/bench33_dual.py \
  --D 60000 --cfg e500_wd2 --pool "$POOL" \
  --seeds "0=140${i}01,1=140${i}02" \
  --target both --heads-mode "$MODE" \
  --snv-pairs "$PAIRS" --snv-weight 1 --snv-cell-weight "$CW" \
  --out-root "$KOO/outputs/ag140/${TAG}"

# Report the cell-difference correlation beside the per-cell ones: the whole point of the
# between-cell term is r(delta), and a term that raises per-cell r while leaving r(delta)
# alone has not done what it was added for.
.venv/bin/python - "$KOO/outputs/ag140/${TAG}" <<'PY'
import glob, json, sys
from pathlib import Path
out = Path(sys.argv[1])
rows = []
for m in glob.glob(str(out / "**/*_meta.json"), recursive=True):
    try:
        rows.append(json.load(open(m)))
    except Exception:
        pass
if not rows:
    print("ag140: WARNING no member metas; cannot report")
    raise SystemExit(0)
def g(r, *names):
    for n in names:
        for src in (r, r.get("report") or {}):
            if isinstance(src, dict) and isinstance(src.get(n), (int, float)):
                return src[n]
    return None
for key, label in (("val_pearson", "val"), ("r_delta", "r(delta)"), ("val_pearson_hepg2", "hepg2")):
    v = [g(r, key) for r in rows]
    v = [x for x in v if x is not None]
    if v:
        print(f"ag140 {out.name}: {label} mean {sum(v) / len(v):.4f} over {len(v)} members")
PY
echo "ag140 $TAG done"
