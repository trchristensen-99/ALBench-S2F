#!/bin/bash
# yd202: build the yeast validation set and the nested base corpora, on CPU.
#
# No GPU: the base corpus is built from MEASURED DREAM rows, so there is no oracle in the
# loop. The architecture wave owns the GPUs and this does not need one.
#SBATCH --job-name=yd202
#SBATCH --partition=cpuq
#SBATCH --account=cshlsbs
#SBATCH --qos=cpuq_base
#SBATCH --cpus-per-task=4
#SBATCH --mem=180G
#SBATCH --time=08:00:00
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/yd202_%j.log
set -euo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
cd "$REPO"
export PYTHONPATH="$PWD:$PWD/experiments"
export ALBENCH_YEAST_DEBOER="$KOO/yeast_deboer"

echo "=== what the existing yeast pools claim ==="
.venv/bin/python scratchpad/dec24/yd202_audit_pools.py 'outputs/grid_pools/yeast_raw/*.npz'

echo "=== validation set (20k held-out DREAM val rows, measured labels) ==="
.venv/bin/python scripts/yeast/build_yeast_corpus.py --what val

echo "=== base corpus: measured random promoters, nested ==="
.venv/bin/python scripts/yeast/build_yeast_corpus.py --what pool \
  --sizes 30000,100000,300000,600000,1000000

echo "=== two-condition corpus: de Boer glucose/glycerol, nested ==="
.venv/bin/python scripts/yeast/build_yeast_corpus.py --what pair \
  --sizes 30000,100000,300000,600000

echo "=== assets ==="
.venv/bin/python -c "import json,sys; sys.path.insert(0,'.'); from albench.core.paths import status; print(json.dumps([r for r in status() if r[0].startswith('yeast')], indent=2))"
ls -la outputs/yeast_corpus/
