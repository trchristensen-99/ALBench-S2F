#!/bin/bash
# ev222: evoloop's own evaluator check on the HUMAN K562 path -- train the unchanged base
# design once, kill it, start it again, and ask it to stop. It answers the three questions a
# search needs answered before it is given a real budget: does the evaluator report progress,
# does it RESUME from its checkpoint, and does it stop when told.
#
# Resume is not decoration here. Each design carries a wall-clock budget counted across
# starts (the measured per_model_cap_min), so a run that silently restarts from epoch 0 would
# spend its budget twice and be scored as if it had converged.
#SBATCH --job-name=ev222chk
#SBATCH --partition=cpuq
#SBATCH --account=cshlsbs
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/ev222_check_%j.log
set -u
export PATH=/cm/shared/apps/slurm/current/bin:$PATH
/grid/koo/home/christen/evoloop_venv/bin/evoloop check \
  /grid/koo/home/christen/nov25_extra/evo_k562_smoke
echo "exit=$?"
