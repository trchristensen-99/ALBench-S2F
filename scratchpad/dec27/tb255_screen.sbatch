#!/bin/bash
# Pick the floor wave's architectures by RUNNING them, not by reading their validation score.
#
# The first preflight found why this step exists: a2_4p0M -- a top-scoring y230 design --
# produces no finite validation Pearson under this harness's recipe. y230 trained each
# proposal with the train_config the PROPOSER chose for it (that one asked for lr 0.0015);
# the floor wave trains every architecture with the same recipe, because a floor measured
# with a different recipe per architecture is not one number. Some proposals do not survive
# that, and the only way to know which is to try.
#
# The smoke recipe is a HARSHER learning-rate test than e150, not a weaker one: OneCycle over
# 2 epochs reaches max_lr almost immediately, where over 150 epochs it ramps for ~45. So a
# design that survives here certainly survives the wave. That makes this screen conservative
# -- it can reject an architecture the wave would have trained fine -- and that is the right
# direction, because the floor is a statement about seed variance and does not depend on
# which particular networks carry it.
#SBATCH --job-name=tb255
#SBATCH --partition=gpuq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --exclude=bamgpu23
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/tb255_%j.log
set -uo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
ARCHDIR=$KOO/dec27/archs
cd "$REPO" || exit 1
export PYTHONPATH="$PWD:$PWD/experiments" MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp
mkdir -p /tmp/$USER/mpl /tmp/$USER/tmp
export AL_RC_MODE=aug AL_ONECYCLE_FULL=1
echo "gpu: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"

echo "############ extract candidates ############"
.venv/bin/python "$KOO/dec27/tb255_extract.py" --yeast "$KOO/outputs/y230" \
  --archdir "$ARCHDIR" --out "$KOO/dec27/tb255_candidates.json" || exit 1

# bench33_yeast.py builds its output directory name out of --arch, so a PATH there produces
# `yeast_/grid/koo/.../c03.py_smoke_30k_...` and a tree of empty directories. Run from the
# architecture directory and pass a bare filename instead.
cd "$ARCHDIR" || exit 1
PASS=""
for F in c*.py; do
  A="${F%.py}"
  echo "############ $A ############"
  timeout 900 "$REPO/.venv/bin/python" "$REPO/scripts/yeast/bench33_yeast.py" \
    --D 30000 --arch "$F" --cfg smoke --seeds 0=1 \
    --max-per-class 64 --out-root "$KOO/outputs/tb253/smoke" \
    && PASS="$PASS $A" || echo "REJECT $A"
done
echo "SURVIVORS:$PASS"
printf '%s\n' $PASS > "$KOO/dec27/tb255_survivors.txt"
echo DONE_tb255
