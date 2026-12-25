#!/bin/bash
# ev223: build and confirm the REAL human K562 evoloop arm.
#
# WHAT THIS ARM IS. A second search ALGORITHM on the corpus our own loop is already searching.
# Loop SHAPE is a spent axis here -- width, depth, elites and prompt framing move residual
# correlation by -0.0005 against a replicate baseline, while corpus identity moves it by
# -0.2527 -- but a different algorithm has never been run on this data at all, and the PI's
# EvoLoop-derived models are strong (test 3-cell Pearson 0.9094-0.9127).
#
# EVERYTHING EXCEPT THE SEARCH IS HELD TO ar195's VALUES: the same two-condition genomic pool
# at D=300,000, the same trainer (arch_autoresearch.train_one), the same 240-bp input
# standard, the same chr19/21/X validation rows, the same AL_RC_MODE/AL_ONECYCLE_FULL, the
# same 40M parameter ceiling and the same measured per-model wall budget. The proposer model
# is the one difference that is NOT matched -- ar195 runs claude-opus-4-5 and this runs
# claude-opus-5 -- and it is stamped in the brief so a readout can see it rather than
# discover it.
#
# WHY claude-opus-5 AND NOT claude-opus-5-5. Measured today (ev225, ev226) on the installed
# CLI 2.1.281: `--model claude-opus-5-5` returns a modelUsage with TWO entries -- 466 input
# tokens and ZERO output tokens billed to claude-opus-5-5, and all 3,860 output tokens with
# 1,493 thinking tokens billed to claude-opus-5. The reply is written by claude-opus-5. A
# one-word probe hides this (it bills one entry), which is why the proposer smoke's
# calls.jsonl said claude-opus-5 while the brief said claude-opus-5-5. Naming the model that
# actually writes is the whole point of stamping it: this is the same defect as LLM_MODEL
# quietly defaulting to sonnet for 139 cells.
#
# EIGHT DESIGNS, because that is the model count ar195 holds fixed for every 300k cell, and
# because 8 x the measured V100 budget (590 min) is 78.7 GPU-hours, inside the 100 GPU-hour
# ceiling for this task even if every design lands on a V100 and uses every minute.
#SBATCH --job-name=ev223setup
#SBATCH --partition=cpuq
#SBATCH --account=cshlsbs
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/ev223_arm_setup_%j.log
set -eu
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
K=/grid/koo/home/christen/nov25_extra
EVO=/grid/koo/home/christen/evoloop_venv/bin/evoloop
PY=/grid/koo/home/christen/evoloop_venv/bin/python
S=$K/evo_k562_arm
POOL=$K/pools_multicell/genomic_d300000.multicell.npz
MODEL=claude-opus-5

rm -rf "$S"
mkdir -p "$K/outputs/evoloop_k562/arm1" "$K/logs"

"$EVO" init "$S" --source "$REPO/evoloop_search/k562/base"
cp "$REPO/evoloop_search/k562/adapter/run.py" "$S/adapter/run.py"
cp "$REPO/evoloop_search/k562/task.md"        "$S/task.md"
cp "$REPO/evoloop_search/k562/brief.yaml"     "$S/brief.yaml"
cp "$K/bin/ev223_site_arm.yaml"               "$S/site.yaml"
"$PY" "$K/bin/ev223_patch_brief.py" "$S/brief.yaml" "$(basename "$POOL")" 300000 8 "$MODEL"

"$EVO" brief "$S" --accept-defaults --confirm "Christen Taylor"
echo "== plan =="
"$EVO" plan "$S"
echo "== cost estimate =="
"$EVO" estimate "$S" || true

"$EVO" controller "$S" --name arm1 --partition cpuq --time 12:00:00 --python "$PY"
echo "wrote $S/run_controller_arm1.sbatch"
