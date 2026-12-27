#!/bin/bash
#SBATCH --job-name=evoloop_arm3
#SBATCH --output=/grid/koo/home/christen/nov25_extra/evo_k562_arm3/controller_arm3.log
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=12:00:00
#SBATCH --signal=B:USR1@180
#SBATCH --partition=cpuq
# NAMED, not inherited. arm2's controller did not say a QoS and took the login default, which
# is `default` -- a GPU QoS capped at 8 jobs per user. That was free on Dec 24 and is not now:
# 8 ar195 GPU jobs hold it, so arm3's controller was submitted, became the 9th, and parked on
# QOSMaxJobsPerUserLimit, which reads exactly like ordinary queueing. The controller wants 2
# CPUs and no GPU, so it has no business in a GPU QoS at all. cpuq_base is the CPU QoS: 40 jobs
# per user, 2-day wall, no GPU TRES. The TimeLimit above is set in the same breath on purpose --
# a QoS whose MaxWall is under the job's limit parks it just as silently.
#SBATCH --qos=cpuq_base
# The controller of search arm3 -- the THIRD run of the one configuration arm1 and arm2 ran.
# Arm1 found state-space-longconv at 0.9566 val / 0.9385 test genomic. Two arms give a
# between-run spread of two points, which is barely a spread; the yardstick the 557 ar195 models
# have to be read against needs a third. Everything is arm2's except the arm id and EVO_CELL_DIR
# (see site.yaml, which also records why this arm is NOT in `fast` and NOT pinned to H100 --
# the per-design training cap follows the GPU class by 5x, and all 17 arm1+arm2 designs ran on
# V100).
#
# NO --from-run. The arms must not inherit each other's knowledge: an arm that starts from
# arm2's leaderboard is a continuation of arm2, not an independent draw, and the spread between
# them would then be a measure of nothing.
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
/grid/koo/home/christen/evoloop_venv/bin/python -m evoloop run /grid/koo/home/christen/nov25_extra/evo_k562_arm3 --name arm3 &
child=$!
wait "$child"
