#!/bin/bash
# Everything that can fail cheaply, failing cheaply: a smoke train of each architecture at
# two epochs on one GPU. The three extracted nets were written by a proposer for a DIFFERENT
# trainer (arch_autoresearch), so "it has a class Net" is not the same as "bench33_yeast can
# build it at n_out=2 and it survives a step". A 12-task wave that discovers that per task
# burns a day of queue; this costs minutes.
#SBATCH --job-name=tb253pf
#SBATCH --partition=gpuq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --exclude=bamgpu23
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/tb253pf_%j.log
set -uo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
ARCHDIR=$KOO/dec27/archs
cd "$REPO" || exit 1
export PYTHONPATH="$PWD:$PWD/experiments" MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp
mkdir -p /tmp/$USER/mpl /tmp/$USER/tmp
export AL_RC_MODE=aug AL_ONECYCLE_FULL=1
echo "gpu: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"

fail=0
for A in dream_rnn a1_1p7M a2_4p0M a3_5p7M; do
  case "$A" in
    dream_rnn) ARG="$A" ;;
    *) ARG="$ARCHDIR/$A.py" ;;
  esac
  echo "############ $A ############"
  # --max-per-class keeps the panel small: this is a smoke run and a subsampled panel is a
  # DIFFERENT endpoint, which is why the real rows above do not pass it.
  .venv/bin/python scripts/yeast/bench33_yeast.py \
    --D 30000 --arch "$ARG" --cfg smoke --seeds 0=1 \
    --max-per-class 64 --out-root "$KOO/outputs/tb253/smoke" || { echo "FAILED $A"; fail=1; }
done
echo "preflight fail=$fail"
echo DONE_tb253pf
exit $fail
