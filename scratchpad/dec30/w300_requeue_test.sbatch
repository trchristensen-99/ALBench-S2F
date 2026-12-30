#!/bin/bash
# w300 REQUEUE TEST -- prove the stop-and-reload path actually WORKS, rather than merely being
# configured.
#
# WHY THIS IS A SEPARATE JOB. Both wave scripts carry `--requeue` on the sbatch line, the
# `#SBATCH --signal=B:USR1@300` directive, the USR1 trap, and `--requeue --resume` on the
# trainer. All four can be present and the path still be dead -- and every one of these has a
# plausible silent failure:
#   * --signal=B:USR1@300 delivers USR1 to the BATCH SHELL. If the script did not trap and
#     forward it, bash's default disposition for USR1 is Term: the job dies instantly and looks
#     like an ordinary preemption.
#   * `wait "$CHILD"` returns as soon as the trap runs, so a single `wait` exits the script
#     while the trainer is still checkpointing, and the checkpoint is lost.
#   * the trainer shells out to `scontrol`, which is NOT on a compute node's default PATH.
#   * the requeued job must find its own earlier work via --resume, or it silently starts over
#     and the "requeue" bought nothing.
#
# Testing this on a real science cell would mean perturbing a 12-36 h run to find out. This job
# reproduces the idiom on a 1-model yeast cell instead, and it is driven by the SAME mechanism
# the real thing uses: --signal=B:USR1@60 fires USR1 60 s before a deliberately short wall.
#
# WHAT A PASS LOOKS LIKE, read from the log afterwards:
#   1. restart counter goes 0 -> 1 (Slurm requeued the job)
#   2. "[trap] USR1" appears (the batch shell caught it and forwarded)
#   3. "[USR1] pausing at the next epoch boundary" (the trainer's handler ran)
#   4. "[requeue] job N requeued; checkpoints kept"
#   5. on the second pass, --resume finds the out_dir and continues
#
# LANE: fast -- priority 4000 so it starts at once, and the whole test is minutes.
#SBATCH --job-name=w300rq
#SBATCH --partition=gpuq
#SBATCH --account=cshlsbs
#SBATCH --qos=fast
# Deliberately SHORT: the point is to reach the wall quickly so USR1 fires. fast MaxWall is 4 h,
# so 8 min clears the QoS limit easily and is nowhere near it.
#SBATCH --time=00:08:00
# 60 s of warning instead of the waves' 300 s, to keep the test short. Same mechanism.
#SBATCH --signal=B:USR1@60
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --constraint=h100
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --exclude=bamgpu23
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/%x_%j.log
set -uo pipefail
K=/grid/koo/home/christen/nov25_extra
SNAP=$K/w300/repo
PY=/grid/wsbs/home_norepl/christen/ALBench-S2F/.venv/bin/python
OUT=$K/outputs/w300_requeue_test

RESTARTS=${SLURM_RESTART_COUNT:-0}
echo "=== w300 requeue test: pass $((RESTARTS + 1)) (SLURM_RESTART_COUNT=$RESTARTS) job=$SLURM_JOB_ID ==="
echo "    $(date -Is) on $(hostname), $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"

# Only the FIRST pass clears the directory. The second pass must find the first pass's work --
# that is the half of the test that proves --resume, as opposed to merely proving the job came
# back.
if [ "$RESTARTS" -eq 0 ]; then
  rm -rf "$OUT"; mkdir -p "$OUT"
else
  echo "    out_dir already holds: $(ls "$OUT" 2>/dev/null | tr '\n' ' ')"
fi

cd "$SNAP" || exit 1
export PYTHONPATH="$SNAP:$SNAP/experiments" MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp
mkdir -p /tmp/$USER/mpl /tmp/$USER/tmp
export PATH="/grid/wsbs/home_norepl/christen/.local/bin:$PATH"
export CLAUDE_BIN=/grid/wsbs/home_norepl/christen/.local/bin/claude
export LLM_MODEL=claude-opus-4-5
export AL_RC_MODE=aug AL_ONECYCLE_FULL=1 AL_ARCH_CONTEXT=none AL_SHIFT_MAX=0
# scontrol is what the trainer shells out to in order to requeue itself, and it is NOT on a
# compute node's default PATH. The trainer has a fallback to the absolute path, but a test that
# relied on the fallback would not be testing what the waves do.
export PATH="/cm/shared/apps/slurm/current/bin:$PATH"
command -v scontrol >/dev/null && echo "    scontrol: $(command -v scontrol)" || echo "    WARNING scontrol not on PATH (trainer will use its absolute-path fallback)"

trap 'echo "[trap] USR1: asking the trainer to checkpoint and requeue"; kill -USR1 "$CHILD" 2>/dev/null' USR1

"$PY" -u -m albench.arch_search.arch_autoresearch \
  --task yeast \
  --reservoir_cache "$SNAP/outputs/yeast_corpus/pair_GluGly_d30000.npz" \
  --val_cache "$SNAP/outputs/yeast_corpus/val_glugly20k.npz" \
  --D 30000 --out_dir "$OUT" \
  --rounds 1 --per_round 1 --max_params 6000000 \
  --model_max_min 30 --budget_hours 1.0 \
  --requeue --resume < /dev/null &
CHILD=$!
RC=0
while kill -0 "$CHILD" 2>/dev/null; do wait "$CHILD"; RC=$?; done
echo "=== pass $((RESTARTS + 1)) finished rc=$RC ==="
exit $RC
