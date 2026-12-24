#!/bin/bash
# yd204: a real --task yeast architecture-search cell, trained and scored.
#
# yd203 proved the yeast data path reaches the proposer (it wrote a Net sized for 150 bp, read
# off args.seq_len) and that all three refusals fire. What it did not produce was a TRAINED
# model: with --per_round 1 and --max_params 4,000,000 the single proposal came back at
# 30,197,569 parameters and was rejected, which is the loop working as designed and a smoke
# with nothing to check.
#
# So: more proposals per round, and headroom above the 4M cap the real wave will want, because
# a smoke whose only job is to produce one scored model should not also be testing whether the
# proposer can hit a size target first time. --max_params stays WELL below the human default
# of 40M, since §1.4 says lighter students are the priority and the point here is one
# converging model, not the best one.
#
# One MIG slice; see yd203 for why migq and why koolab/bio_ai.
#SBATCH --job-name=yd204
#SBATCH --partition=migq
#SBATCH --account=koolab
#SBATCH --qos=bio_ai
#SBATCH --gres=gpu:nvidia_h100_nvl_1g.12gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=06:00:00
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/yd204_%j.log
set -uo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
cd "$REPO"
export PYTHONPATH="$PWD:$PWD/experiments" MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp
mkdir -p /tmp/$USER/mpl /tmp/$USER/tmp "$KOO/outputs/yd204"
OUT="$KOO/outputs/yd204/cell_yeast_r1"
export LLM_MODEL="${LLM_MODEL:-claude-opus-4-5}"
export PATH="/grid/wsbs/home_norepl/christen/.local/bin:$PATH"
export CLAUDE_BIN=/grid/wsbs/home_norepl/christen/.local/bin/claude
command -v claude >/dev/null || { echo "yd204: claude CLI not on PATH"; exit 1; }
export AL_RC_MODE=aug

# Unbuffered and NOT piped through tail: a pipe holds the whole run's output until the job
# ends, which is how the first attempt was unobservable for twenty minutes.
.venv/bin/python -u -m albench.arch_search.arch_autoresearch \
  --task yeast \
  --reservoir_cache outputs/yeast_corpus/random_d30000.npz \
  --val_cache outputs/yeast_corpus/val_dream20k.npz \
  --D 30000 --out_dir "$OUT" \
  --rounds 2 --per_round 3 --max_params 8000000 --elites 0 \
  --model_max_min 15
rc=$?
echo "arch loop rc=$rc"

echo "############ WHAT WAS WRITTEN ############"
ls -la "$OUT"
.venv/bin/python scratchpad/dec24/yd203_check.py "$OUT"
chk=$?
echo "yd204 arch_rc=$rc check_rc=$chk"
exit $(( rc != 0 || chk != 0 ))
