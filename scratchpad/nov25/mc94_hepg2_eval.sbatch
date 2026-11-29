#!/bin/bash
# mc94: HepG2 labels for the VALIDATION set and the eval battery.
#
# The two-cell work has been described as unblocked since mc65 labelled the training pools
# on the 25th. It is not: a two-headed student needs a HepG2 target to select on and to be
# scored against, and neither exists. `val_v0c` carries one `oracle_labels` column, and
# `test_sets_ag_s2_chrsplit` carries none for HepG2 at all -- checked directly rather than
# taken from the note saying the battery had been relabelled.
#
# So this is the actual prerequisite, and it is small: seventeen eval sets plus the
# validation set, a few hundred thousand sequences, at roughly 300/s.
#
# OOF for the three real-sequence sets. genomic, ood and snv sit inside the oracle's own
# training pool, so an ensemble prediction on them is partly a memory of the label. The
# labeller scores those out-of-fold and the others with the full ensemble; keeping that
# distinction is what makes a held-out number held out.
#SBATCH --job-name=mc94
#SBATCH --partition=gpuq
#SBATCH --account=cshlsbs
#SBATCH --qos=fast
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=04:00:00
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/mc94_%j.log
set -euo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
cd "$REPO"
export PYTHONPATH="$PWD:$PWD/experiments"
export MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp HP_ALLOW_UNSTAMPED=1
OUT="$KOO/eval_multicell"
mkdir -p "$OUT" "$KOO/logs" /tmp/$USER/mpl /tmp/$USER/tmp

echo "=== 1. the eval battery, both cells ==="
.venv/bin/python scripts/label_pool_multicell.py relabel-eval \
  --outdir "$OUT" --cells k562,hepg2 --mode ensemble

echo "=== 2. the validation set, both cells ==="
VAL=$(.venv/bin/python -c "from albench.paths import resolve; print(resolve('val_v0c'))")
.venv/bin/python scripts/label_pool_multicell.py label \
  --in "$VAL" --outdir "$OUT" --cells k562,hepg2 --mode ensemble

echo "=== what landed ==="
ls -la "$OUT" | tail -22
# The K562 column this produces must reproduce the one already in use, or the two heads
# would be trained against labels on different scales and every delta would be an artefact
# of the labelling rather than of the cells.
.venv/bin/python - <<'PY'
import glob, os
import numpy as np
from albench.paths import resolve
out = "/grid/koo/home/christen/nov25_extra/eval_multicell"
v = sorted(glob.glob(f"{out}/*val*multicell.npz")) + sorted(glob.glob(f"{out}/*v0c*multicell.npz"))
if v:
    z = np.load(v[0], allow_pickle=True)
    o = np.load(resolve("val_v0c"), allow_pickle=True)
    a = np.asarray(z["k562_label"], float)
    b = np.asarray(o["oracle_labels"], float)
    n = min(len(a), len(b))
    r = float(np.corrcoef(a[:n], b[:n])[0, 1])
    print(f"validation K562 agreement with the existing column: r={r:.6f}, "
          f"max|diff|={float(np.abs(a[:n]-b[:n]).max()):.4f}")
    if r < 0.999:
        raise SystemExit("the relabelled K562 column disagrees with the one in use")
PY
echo "mc94 done"
