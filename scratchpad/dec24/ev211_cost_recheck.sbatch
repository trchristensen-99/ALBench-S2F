#!/bin/bash
#SBATCH --job-name=ev211
#SBATCH --partition=cpuq
#SBATCH --qos=cpuq_base
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=/grid/wsbs/home_norepl/christen/ALBench-S2F/scratchpad/dec24/logs/ev211_%j.log
#
# ev210 printed "-" for the median training minutes because it looked in models.jsonl, which
# carries only the design's identity; the run record is in runs.jsonl. A tool quoted in the
# handoff that silently prints a dash is worse than no tool, so this re-runs it after the fix.
set -u
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
"$REPO/.venv/bin/python" "$REPO/scratchpad/dec24/ev210_cost_summary.py" \
  /grid/koo/home/christen/evo_cc24/runs/main \
  /grid/koo/home/christen/evo_cc24_r2/runs/main \
  /grid/koo/home/christen/evo_cc24_r3/runs/main \
  /grid/koo/home/christen/evo_lin24/runs/main \
  /grid/koo/home/christen/evo_cc52/runs/main
