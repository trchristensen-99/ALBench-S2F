#!/bin/bash
# yd203: does the yeast path produce a real, scored yeast student, end to end?
#
# Two runs, one job, because "the code exists" is not the claim being made:
#
#   1. the yeast student harness: one DREAM-RNN student on the 30k nested corpus, scored on
#      the real DREAM eval panel by class;
#   2. the architecture loop under --task yeast: one round, one proposal, same corpus and
#      panel, so the loop's own artefacts exist and ar195_verify.py has something to read.
#
# It also runs the REFUSALS, because a guard that has never fired is a guard nobody has
# tested: --task yeast without --val_cache, and --task yeast with the human --flank_ctx.
# Both must exit non-zero with the explanation, and the job fails if either succeeds.
#
# ONE MIG SLICE, not a card. The architecture wave owns every full GPU: slow_nice sits at its
# MaxJobsPU of 40 and default at its 8, so a job there would only pend. migq's 28 H100-NVL
# 1g.12gb slices are otherwise idle and a smoke test is exactly what they are for -- 3 to 6
# times slower than a full H100 and completely out of the wave's way. migq refuses the `mig`
# QOS itself (probed 2026-11-08). `fast` and `default` are both at their GPU cap under the
# cshlsbs account (gres/gpu=4 and 8, all taken by the wave), so this runs under the koolab
# account's bio_ai QOS, which this user is associated with and has no jobs on.
#SBATCH --job-name=yd203
#SBATCH --partition=migq
#SBATCH --account=koolab
#SBATCH --qos=bio_ai
#SBATCH --gres=gpu:nvidia_h100_nvl_1g.12gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=04:00:00
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/yd203_%j.log
set -uo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
cd "$REPO"
export PYTHONPATH="$PWD:$PWD/experiments" MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp
mkdir -p /tmp/$USER/mpl /tmp/$USER/tmp "$KOO/outputs/yd203b"
CORPUS=outputs/yeast_corpus/random_d30000.npz
VAL=outputs/yeast_corpus/val_dream20k.npz
OUT="$KOO/outputs/yd203b"
python3 -c "import sys; print(sys.version)" 2>/dev/null || true
nvidia-smi --query-gpu=name --format=csv,noheader || true

fail=0

echo "############ 1. REFUSALS (each must exit non-zero) ############"
# SUPERSEDED 2026-12-24. This used to assert that --task yeast REFUSES to start without
# --val_cache. It no longer does: it resolves the yeast validation asset whose label-column
# count matches the corpus, and prints which one. The guard's purpose -- never reach for the
# human chr19/21/X default -- is served better by that than by refusing, and the replacement
# checks (a corpus and a validation set that disagree on column count, in BOTH directions)
# are in scratchpad/dec24/yd207_two_condition.sbatch. Run that one; this is kept so the
# single-condition numbers in docs/YEAST_HANDOFF.md §3.3 can be reproduced.
echo "--- no --val_cache: now RESOLVES the matching yeast validation set, not refused ---"
.venv/bin/python -m albench.arch_search.arch_autoresearch \
  --task yeast --reservoir_cache "$CORPUS" --D 30000 --out_dir "$OUT/refuse_a" \
  --rounds 0 --per_round 1 2>&1 | grep -E "val_cache|task=yeast" | head -3

echo "--- human --flank_ctx on a yeast run ---"
.venv/bin/python -m albench.arch_search.arch_autoresearch \
  --task yeast --reservoir_cache "$CORPUS" --D 30000 --out_dir "$OUT/refuse_b" \
  --val_cache "$VAL" --flank_ctx 20 --shift_max 10 --rounds 1 --per_round 1 2>&1 | tail -6
if [ "${PIPESTATUS[0]}" -eq 0 ]; then echo "FAIL: accepted the human input standard"; fail=1; fi

echo "--- a HUMAN pool passed to the yeast path ---"
.venv/bin/python -m albench.arch_search.arch_autoresearch \
  --task yeast --reservoir_cache outputs/grid_pools/k562_nested/genomic_d30000.npz \
  --D 30000 --out_dir "$OUT/refuse_c" --val_cache "$VAL" --rounds 1 --per_round 1 2>&1 | tail -6
if [ "${PIPESTATUS[0]}" -eq 0 ]; then echo "FAIL: accepted a human pool"; fail=1; fi

echo "############ 2. THE STUDENT HARNESS ############"
.venv/bin/python scripts/yeast/bench33_yeast.py \
  --D 30000 --arch dream_rnn --cfg smoke --seeds 0=123456 \
  --corpus "$CORPUS" --val "$VAL" \
  --out-root "$OUT/bench" 2>&1 | tail -25
[ "${PIPESTATUS[0]}" -eq 0 ] || { echo "FAIL: bench33_yeast"; fail=1; }

echo "############ 3. THE ARCHITECTURE LOOP, --task yeast ############"
# The proposer is a CLI, and a compute node does not have it on PATH -- the first attempt
# reported `FileNotFoundError: 'claude'` four rounds running and aborted with nothing trained.
# Same block the wave's launchers use (scratchpad/dec23/ar195_multicond.sbatch).
export LLM_MODEL="${LLM_MODEL:-claude-opus-4-5}"
export PATH="/grid/wsbs/home_norepl/christen/.local/bin:$PATH"
export CLAUDE_BIN=/grid/wsbs/home_norepl/christen/.local/bin/claude
command -v claude >/dev/null || { echo "yd203: claude CLI not on PATH"; fail=1; }
export AL_RC_MODE=${AL_RC_MODE:-aug}
.venv/bin/python -m albench.arch_search.arch_autoresearch \
  --task yeast --reservoir_cache "$CORPUS" --D 30000 \
  --val_cache "$VAL" --out_dir "$OUT/cell_yeast_smoke" \
  --rounds 1 --per_round 1 --max_params 4000000 --elites 0 \
  --model_max_min 20 2>&1 | tail -40
[ "${PIPESTATUS[0]}" -eq 0 ] || { echo "FAIL: arch loop"; fail=1; }

echo "############ 4. WHAT WAS WRITTEN ############"
ls -la "$OUT/bench"/*/ "$OUT/cell_yeast_smoke" 2>&1 | head -40
.venv/bin/python scratchpad/dec24/yd203_check.py "$OUT/bench" "$OUT/cell_yeast_smoke" || fail=1

echo "yd203 exit fail=$fail"
exit $fail
