#!/bin/bash
# w300 SWEEPER -- the thing that makes this wave survive without a human.
#
# THE GAP IT CLOSES. `#SBATCH --requeue` only covers PREEMPTION and node failure. It does NOT
# restart a job whose script exited non-zero, and the architecture loop has a specific,
# expected non-zero exit: 75, "rate limited, back off". The y230 waves absorbed that by looping
# over several cells per task and sleeping 20 min on a 75; these waves run ONE cell per task
# (the guard that stopped the manifest-drain bug), so a rate-limited cell simply dies. Twelve
# cells all calling one LLM endpoint makes that a real possibility overnight, and a dead cell
# is exactly "a state only a human can rescue".
#
# WHAT IT DOES, AND WHAT IT DELIBERATELY WILL NOT DO. Every 20 minutes it asks, per cell:
#   done?    -> a COMPLETE file in the cell dir. Skip forever.
#   alive?   -> a squeue entry for this wave, or any file in the cell dir touched within
#               STALE_MIN. The loop checkpoints EVERY epoch under --requeue, so a healthy cell
#               always has fresh mtimes; this is why mtime is a sound liveness probe here and
#               would not be in a trainer that only wrote at the end.
#   neither? -> resubmit that ONE array task, at most MAX_RETRY times.
#
# MAX_RETRY IS THE POINT. An unbounded sweeper that resubmits a cell failing for a structural
# reason (bad flag, missing pool) burns the GPU allocation all night and produces nothing. The
# retry count is persisted per cell, so a cell that has failed 3 times is left alone and
# REPORTED rather than retried forever.
#
# STALE_MIN is 120, not 30. The first LLM call of a round can take many minutes, and a model at
# the human D=300k cap may train for 170. 120 minutes is comfortably longer than any gap a
# healthy cell produces and short enough to recover a dead one the same night.
#
# Resubmission is SAFE because every cell runs with --resume: a restarted cell rebuilds its
# history from its own out_dir and continues, rather than starting the wave again.
#
# Run it as a job (it must not sit on a login node):
#   sbatch --job-name=w300sw --partition=cpuq --account=cshlsbs --qos=cpu_snice \
#          --time=3-00:00:00 --cpus-per-task=1 --mem=2G \
#          --output=$K/logs/w300sw_%j.log --wrap "bash $K/w300/w300_sweeper.sh"
set -uo pipefail
K=/grid/koo/home/christen/nov25_extra
W=$K/w300
SB=/cm/shared/apps/slurm/current/bin/sbatch
SQ=/cm/shared/apps/slurm/current/bin/squeue
MAN=$W/w300_cells.tsv
STATE=$W/sweeper_retries.tsv
INTERVAL_S=${INTERVAL_S:-1200}
STALE_MIN=${STALE_MIN:-120}
MAX_RETRY=${MAX_RETRY:-3}
DEADLINE=$(( $(date +%s) + ${RUN_HOURS:-60} * 3600 ))

[ -s "$MAN" ] || { echo "sweeper: no cell manifest at $MAN"; exit 1; }
touch "$STATE"

retries_of() { grep -P "^$1\t" "$STATE" 2>/dev/null | tail -1 | cut -f2 || echo 0; }
bump() { echo -e "$1\t$(( $(retries_of "$1") + 1 ))\t$(date -Is)" >> "$STATE"; }

echo "=== w300 sweeper started $(date -Is) ==="
echo "    manifest=$MAN interval=${INTERVAL_S}s stale=${STALE_MIN}min max_retry=$MAX_RETRY"

while [ "$(date +%s)" -lt "$DEADLINE" ]; do
  # One squeue call per pass, not one per cell: 12 cells x a squeue each, every 20 min, is
  # needless load on the controller.
  INQ=$("$SQ" -h -u christen -o "%j %T" 2>/dev/null)
  nd=0; na=0; nr=0; nx=0
  while IFS=$'\t' read -r cell wave arr args; do
    case "$cell" in ''|'#'*) continue;; esac
    dir=$K/outputs/$wave/$cell
    if [ -f "$dir/COMPLETE" ]; then nd=$((nd+1)); continue; fi

    alive=0
    # Fresh mtime anywhere in the cell dir => the loop is working. -mmin -N is "modified less
    # than N minutes ago"; `head -1` makes it a cheap existence test on a big dir.
    if [ -d "$dir" ] && [ -n "$(find "$dir" -newermt "-${STALE_MIN} minutes" -print -quit 2>/dev/null)" ]; then
      alive=1
    fi
    # A cell whose dir does not exist yet is PENDING, not dead -- do not resubmit it just
    # because the scheduler has not started it. This is why the queue is consulted at all.
    if [ "$alive" -eq 0 ] && [ ! -d "$dir" ] && echo "$INQ" | grep -q "^$wave "; then
      alive=1
    fi

    if [ "$alive" -eq 1 ]; then na=$((na+1)); continue; fi

    r=$(retries_of "$cell"); r=${r:-0}
    if [ "$r" -ge "$MAX_RETRY" ]; then
      nx=$((nx+1))
      echo "$(date -Is) GIVE-UP $cell after $r retries -- left alone deliberately; a cell failing structurally would otherwise burn the allocation all night"
      continue
    fi
    echo "$(date -Is) RESUBMIT $cell (retry $((r+1))/$MAX_RETRY): no COMPLETE and nothing touched in ${STALE_MIN} min"
    # shellcheck disable=SC2086
    out=$("$SB" --array=$arr $args 2>&1)
    if [ $? -eq 0 ]; then
      echo "    -> $out"; bump "$cell"; nr=$((nr+1))
    else
      echo "    -> SUBMIT FAILED: $out"; bump "$cell"
    fi
  done < "$MAN"
  echo "$(date -Is) pass: done=$nd alive=$na resubmitted=$nr given-up=$nx  (denominator $(grep -cvE '^#|^$' "$MAN") cells)"
  [ "$nd" -eq "$(grep -cvE '^#|^$' "$MAN")" ] && { echo "all cells COMPLETE; sweeper exiting"; break; }
  sleep "$INTERVAL_S"
done
echo "=== w300 sweeper finished $(date -Is) ==="
