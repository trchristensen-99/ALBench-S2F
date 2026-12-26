#!/bin/bash
#SBATCH --job-name=evoloop_arm2
#SBATCH --output=/grid/koo/home/christen/nov25_extra/evo_k562_arm2/controller_arm2.log
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=12:00:00
#SBATCH --signal=B:USR1@180
#SBATCH --partition=cpuq
# The controller of the search arm2 -- the REPLICATE of arm1 at identical settings. Arm1 found
# state-space-longconv at 0.9566 val / 0.9385 test genomic, but one arm cannot say whether that
# beats our own loop or merely beat its own noise: the between-run spread is the yardstick. This
# arm supplies it. Everything is arm1's except the arm id and EVO_CELL_DIR (see site.yaml).
#
# It is light: it follows the training jobs, which are jobs of their own and go on whatever happens to this one.
# When it starts again it finds them by their ids.
# Shortly before its time limit Slurm signals it; it then stops cleanly and puts itself back in the queue. It
# requeues itself only then, never after ending by itself (budget spent, paused, stalled) and never after a crash.


# The controller submits the design jobs, so it needs sbatch. Not every cpuq node has the
# Slurm bin on a login-style PATH -- the first relaunch landed on bam34 and the whole run
# paused with "[Errno 2] No such file or directory: 'sbatch'" -- so it is named here rather
# than inherited from whichever node the controller happens to get.
export PATH=/cm/shared/apps/slurm/current/bin:$PATH
# The proposer binary, for the same reason as sbatch above: the arm died rc=0 after one
# design with "the `claude` binary was not found on PATH", which reads as a finished run.
export PATH=/grid/koo/home/christen/.local/bin:$PATH
command -v claude >/dev/null || { echo "[controller] claude not on PATH; refusing to start"; exit 1; }
command -v sbatch >/dev/null || { echo "[controller] sbatch not on PATH; refusing to start"; exit 1; }

requeue() {
  kill -TERM "$child" 2>/dev/null; wait "$child"
  echo "[controller] time limit near: requeueing"; scontrol requeue "$SLURM_JOB_ID"
}
trap requeue USR1
/grid/koo/home/christen/evoloop_venv/bin/python -m evoloop run /grid/koo/home/christen/nov25_extra/evo_k562_arm2 --name arm2 &
child=$!
wait "$child"
