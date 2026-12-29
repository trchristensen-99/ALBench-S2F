#!/bin/bash
#SBATCH --job-name=evoloop_arm4
#SBATCH --output=/grid/koo/home/christen/nov25_extra/evo_k562_arm4/controller_arm4.log
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=12:00:00
#SBATCH --signal=B:USR1@180
#SBATCH --partition=cpuq
# NAMED, not inherited, and named in the same breath as the TimeLimit above. arm2's controller
# did not say a QoS and took the login default -- `default`, a GPU QoS capped at 8 jobs per
# user -- so arm3's controller became the 9th job and parked on QOSMaxJobsPerUserLimit, which
# reads exactly like ordinary queueing. The controller wants 2 CPUs and NO GPU, so it has no
# business in a GPU QoS at all, and it would also be spending one of the eight GPU job slots
# that this arm's own designs need. cpuq_base is the CPU QoS: 40 jobs per user, 2-day wall, no
# GPU TRES, so the controller and the designs cannot compete for the same counter.
#SBATCH --qos=cpuq_base
# The controller of search arm4 -- the FOURTH run of the one configuration arm1, arm2 and arm3
# ran, and the only thing that differs is the arm id, the cell directory and the order of the
# QoS cascade (see site.yaml, which gives the measurement behind each).
#
# WHY A FOURTH. The 25 designs of arm1+arm2+arm3 are three draws from one configuration, and
# what they exist to produce is the BETWEEN-RUN SPREAD that the ~759 models of our own ar195
# loop have to be read against. A spread from three points has two degrees of freedom and a
# standard error around half its own size. A fourth point takes it to three df. That is a
# modest gain, and it is why this arm is tonight's SECOND priority behind yeast replicate
# cells -- but it is a far better use of an idle V100 than model 760 of ar195, because ar195's
# marginal model is worth almost nothing while the yardstick it is measured against still
# rests on three numbers.
#
# NO --from-run. The arms must not inherit each other's knowledge: an arm that starts from
# arm3's leaderboard is a continuation of arm3, not an independent draw, and the spread between
# them would then be a measure of nothing. This is also why EVO_CELL_DIR in site.yaml points at
# a NEW directory -- design numbering restarts at R1 in a new run, so a shared cell dir would
# have arm4 overwrite arm1-3's artefacts with files of the same name.
#
# It is light: it follows the training jobs, which are jobs of their own and go on whatever happens to this one.
# When it starts again it finds them by their ids.
# Shortly before its time limit Slurm signals it; it then stops cleanly and puts itself back in the queue. It
# requeues itself only then, never after ending by itself (budget spent, paused, stalled) and never after a crash.


# The controller submits the design jobs, so it needs sbatch. Not every cpuq node has the
# Slurm bin on a login-style PATH -- arm3's first relaunch landed on bam34 and the whole run
# paused with "[Errno 2] No such file or directory: 'sbatch'" -- so it is named here rather
# than inherited from whichever node the controller happens to get.
export PATH=/cm/shared/apps/slurm/current/bin:$PATH
# The proposer binary, for the same reason as sbatch above: an earlier arm died rc=0 after one
# design with "the `claude` binary was not found on PATH", which reads as a finished run.
export PATH=/grid/koo/home/christen/.local/bin:$PATH
command -v claude >/dev/null || { echo "[controller] claude not on PATH; refusing to start"; exit 1; }
command -v sbatch >/dev/null || { echo "[controller] sbatch not on PATH; refusing to start"; exit 1; }

requeue() {
  kill -TERM "$child" 2>/dev/null; wait "$child"
  echo "[controller] time limit near: requeueing"; scontrol requeue "$SLURM_JOB_ID"
}
trap requeue USR1
/grid/koo/home/christen/evoloop_venv/bin/python -m evoloop run /grid/koo/home/christen/nov25_extra/evo_k562_arm4 --name arm4 &
child=$!
wait "$child"
