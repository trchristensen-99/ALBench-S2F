#!/bin/bash
# ev221: build the HUMAN K562 evoloop search folder and confirm its brief, for a SMOKE run.
#
# Smoke first, scale second. evoloop_search/k562 was packaged very recently and its only
# human exercise was two stub dry runs (Dec 16) that trained on a one-column pool with a
# random validation carve and an 800-epoch allowance -- none of which is what our loop does.
# The evaluator was rewritten today; this builds a 4-design run on the REAL two-condition
# corpus at D=10k to see the rewrite work before any GPU hour goes on a real arm.
#SBATCH --job-name=ev221setup
#SBATCH --partition=cpuq
#SBATCH --account=cshlsbs
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/ev221_setup_%j.log
set -eu
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
K=/grid/koo/home/christen/nov25_extra
EVO=/grid/koo/home/christen/evoloop_venv/bin/evoloop
S=$K/evo_k562_smoke

rm -rf "$S" "$K/outputs/evoloop_k562/smoke"
mkdir -p "$K/outputs/evoloop_k562/smoke" "$K/logs"

# --source brings in base/model.py; init also writes adapter/evojob.py, which must match the
# installed evoloop and is therefore never copied from our repository.
"$EVO" init "$S" --source "$REPO/evoloop_search/k562/base"
cp "$REPO/evoloop_search/k562/adapter/run.py" "$S/adapter/run.py"
cp "$REPO/evoloop_search/k562/task.md"        "$S/task.md"
cp "$REPO/evoloop_search/k562/brief.yaml"     "$S/brief.yaml"
cp "$K/bin/ev220_site_smoke.yaml"             "$S/site.yaml"

# The stub proposer costs nothing and answers instantly, so this run tests the DATA path and
# the artefact path only. The proposer is tested separately (ev222), because a failure in one
# must not be read as a failure in the other.
"$EVO" brief "$S" \
  --answer agents.backend=stub \
  --answer budget.evaluations=4 \
  --answer budget.model_dollars=0 \
  --answer compute.scheduler=slurm \
  --answer compute.gpus=4 \
  --accept-defaults --confirm "Christen Taylor"

echo "== plan =="
"$EVO" plan "$S"

# The controller is a job too: it shells out to sbatch for each design, so it must not sit on
# a login node, and it requeues itself at its time limit so a long arm survives.
"$EVO" controller "$S" --name smoke --partition cpuq --time 04:00:00 \
  --python /grid/koo/home/christen/evoloop_venv/bin/python
echo "== controller script =="
cat "$S/run_controller_smoke.sbatch"
