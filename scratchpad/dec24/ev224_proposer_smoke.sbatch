#!/bin/bash
# ev224: the PROPOSER smoke -- three designs at D=10k with the real agent backend.
#
# ev222 proved the evaluator (report, resume, stop, the right columns, the right validation
# set, the loop's artefact layout). What it did not touch is the half of the system that
# actually differs between the two searches: the agent that writes the designs. This runs it
# small, on the real two-condition corpus but at D=10k, so that "the proposer answers, and it
# is the model we asked for" is established from the run's own calls.jsonl before a real arm
# spends GPU hours finding out.
#SBATCH --job-name=ev224smoke
#SBATCH --partition=cpuq
#SBATCH --account=cshlsbs
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/ev224_proposer_%j.log
set -eu
export PATH=/cm/shared/apps/slurm/current/bin:$PATH
# The agents shell out to this; it is not on a compute node's PATH, and the controller's own
# environment is what the backend sees.
export PATH=/grid/wsbs/home_norepl/christen/.local/bin:$PATH
export HOME=/grid/wsbs/home_norepl/christen
K=/grid/koo/home/christen/nov25_extra
EVO=/grid/koo/home/christen/evoloop_venv/bin/evoloop
S=$K/evo_k562_smoke

rm -rf "$K/outputs/evoloop_k562/smoke2"
mkdir -p "$K/outputs/evoloop_k562/smoke2"
# A separate cell directory, so the smoke's artefacts can never be pooled with the arm's.
python3 - "$S/site.yaml" <<'PY'
import re, sys
p = sys.argv[1]
t = open(p).read().replace("/outputs/evoloop_k562/smoke\"", "/outputs/evoloop_k562/smoke2\"")
open(p, "w").write(t)
print("cell dir now:", [l for l in t.splitlines() if "EVO_CELL_DIR" in l])
PY

"$EVO" brief "$S" \
  --answer agents.backend=claude_code \
  --answer agents.default_model=claude-opus-5-5 \
  --answer budget.evaluations=3 \
  --answer budget.model_dollars=5 \
  --accept-defaults --confirm "Christen Taylor"

"$EVO" controller "$S" --name smoke2 --partition cpuq --time 02:00:00 \
  --python /grid/koo/home/christen/evoloop_venv/bin/python
# --export=ALL so the controller inherits this job's PATH: it shells out to sbatch for the
# designs AND to the claude CLI for the agents, and neither is on a bare job's PATH.
sbatch --export=ALL --account=cshlsbs --partition=cpuq "$S/run_controller_smoke2.sbatch"
