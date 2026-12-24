#!/bin/bash
# yd205: the repo's own checks, on the cluster, after the yeast changes.
#SBATCH --job-name=yd205
#SBATCH --partition=cpuq
#SBATCH --account=cshlsbs
#SBATCH --qos=cpuq_base
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/yd205_%j.log
set -uo pipefail
cd /grid/wsbs/home_norepl/christen/ALBench-S2F
export PYTHONPATH="$PWD:$PWD/experiments" MPLCONFIGDIR=/tmp/$USER/mpl
mkdir -p /tmp/$USER/mpl
echo "=== albench doctor ==="
.venv/bin/python -m albench.cli doctor 2>&1 | tail -45
echo "=== albench list (yeast-capable strategies) ==="
.venv/bin/python -m albench.cli list 2>&1 | head -30
echo "=== pytest ==="
.venv/bin/python -m pytest tests/ -q 2>&1 | tail -20
echo "=== ruff ==="
.venv/bin/python -m ruff check albench/yeast scripts/yeast tests/test_yeast_standard.py 2>&1 | tail -10
