#!/bin/bash
# yd232: does standardising the loss per condition change anything on glucose/glycerol?
#
# docs/YEAST_HANDOFF.md §3.2(g) says the loss should be standardised and that nothing had
# measured whether it moves the contrast on THIS pair, whose two columns have nearly equal
# variance (17.2 against 18.1). This is that measurement, and it is an A/B rather than a
# re-run: the same architecture, the same corpus, the same three seeds, the same recipe,
# one bit different.
#
# The instrument is bench33_yeast.py and not the architecture loop on purpose. The loop's
# designs are LLM-proposed and differ between runs, so "with" and "without" would not be
# the same model; this trains dream_rnn, which is fixed, and the only thing that varies is
# the flag. Per-condition r, the contrast endpoint (r2_diff x var(diff), absolute recovered
# variance -- never a ratio, which would reward an easy pair) and the calibration slope are
# all written by the harness into each model's meta, so the comparison is read back out of
# the artefacts rather than off this launcher.
#
# Submit twice:  sbatch yd232_std_ab.sbatch auto [D]  (standardised; auto = on for 2 cols)
#                sbatch yd232_std_ab.sbatch off  [D]  (the control)
# D defaults to 100000. A second pair at 30000 costs little and is insurance: the harness
# logs nothing until a model finishes, so a per-epoch cost three times the estimate would
# otherwise be discovered as an 8-hour job with one seed in it.
#
# ONE MIG SLICE per arm. The architecture wave owns every full GPU (slow_nice is at its
# MaxJobsPU of 40 and default is full); migq's H100-NVL 1g.12gb slices are what a
# measurement like this is for. migq refuses the `mig` QOS itself, so this runs under
# koolab/bio_ai as yd207 did.
#SBATCH --job-name=yd232ab
#SBATCH --partition=migq
#SBATCH --account=koolab
#SBATCH --qos=bio_ai
#SBATCH --gres=gpu:nvidia_h100_nvl_1g.12gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --exclude=bamgpu23
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/yd232ab_%j.log
set -uo pipefail
MODE="${1:-auto}"
D="${2:-100000}"
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
cd "$REPO"
export PYTHONPATH="$PWD:$PWD/experiments" MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp
mkdir -p /tmp/$USER/mpl /tmp/$USER/tmp "$KOO/outputs/yd232"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
echo "yd232 arm: --standardize-loss $MODE at D=$D"

.venv/bin/python scripts/yeast/bench33_yeast.py \
  --D "$D" --arch dream_rnn --cfg e60 \
  --seeds 0=123456,1=654321,2=246810 \
  --standardize-loss "$MODE" \
  --out-root "$KOO/outputs/yd232"
rc=$?
echo "yd232 arm $MODE D=$D rc=$rc"
exit $rc
