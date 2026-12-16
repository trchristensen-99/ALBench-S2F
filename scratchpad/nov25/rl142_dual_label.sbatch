#!/bin/bash
# rl142: relabel a training pool in BOTH cells, so a between-cell loss has something to learn.
#
# Every selection so far was labelled with --cells k562, so no pool carries a hepg2_label and
# the cell-difference term in ag140 has no target. The labeller's own default is both cells;
# passing one was what restricted it.
#
# Both cells are labelled by the same oracle ensemble in the same pass, so the DIFFERENCE
# between them is not contaminated by two oracles disagreeing about scale -- which is the
# quantity the auxiliary loss is trained on, and the one that would be quietly wrong if the
# two columns came from separate runs.
#SBATCH --job-name=rl142
#SBATCH --partition=gpuq
#SBATCH --account=cshlsbs
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G   # measured: the labelling path peaks near the pm124 family
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/rl142_%j.log
set -euo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
cd "$REPO"
export PYTHONPATH="$PWD:$PWD/experiments" ALBENCH_REPO="$REPO"
export MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp HP_ALLOW_UNSTAMPED=1
mkdir -p "$KOO/logs" "$KOO/pools/dual" /tmp/$USER/mpl /tmp/$USER/tmp

SEL="$KOO/pools/sel_pm124_union6_300000_epistemic.npz"
[ -f "$SEL" ] || { echo "rl142: no selection at $SEL"; exit 1; }

.venv/bin/python scripts/label_pool_multicell.py label \
  --in "$SEL" --outdir "$KOO/pools/dual" --cells k562,hepg2 --mode ensemble --overwrite

OUT="$KOO/pools/dual/$(basename "$SEL" .npz).multicell.npz"
.venv/bin/python - "$OUT" <<'PY'
import sys
import numpy as np
z = np.load(sys.argv[1], allow_pickle=True)
need = ("k562_label", "hepg2_label")
missing = [k for k in need if k not in z.files]
if missing:
    raise SystemExit(f"rl142: {sys.argv[1]} still lacks {missing}; a cell-delta loss cannot train")
a = np.asarray(z["k562_label"], float)
b = np.asarray(z["hepg2_label"], float)
d = a - b
print(f"rl142: {len(a):,} rows labelled in both cells")
print(f"  K562 mean {a.mean():.3f}  HepG2 mean {b.mean():.3f}")
print(f"  difference: mean {d.mean():+.3f}, sd {d.std():.3f}, r(K562,HepG2) = {np.corrcoef(a, b)[0, 1]:.4f}")
# If the two cells agreed almost perfectly the difference would be noise and no loss could
# learn it, so this is the number that says whether the term is worth training at all.
if abs(np.corrcoef(a, b)[0, 1]) > 0.98:
    print("  WARNING the two cells barely differ here; a between-cell term has little to learn")
PY
echo "rl142 done -> $OUT"
