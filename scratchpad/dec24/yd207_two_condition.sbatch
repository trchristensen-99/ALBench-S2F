#!/bin/bash
# yd207: does the yeast loop actually run on the GLUCOSE/GLYCEROL target, end to end?
#
# yd203/yd204 proved the yeast data path works -- on the SINGLE-condition corpus. The thing
# the study buys oligos for is the difference between two conditions, and until today there
# was no two-condition yeast validation set at all, so the documented command trained on one
# label space and selected on another without crashing. This job is the evidence that the
# two-condition path works and that the single-condition one still does.
#
# Five parts, in the order a failure is cheapest to find:
#
#   1. the REFUSALS, each of which must exit non-zero. A guard that has never fired is a
#      guard nobody has tested, and the two new ones (a corpus and a validation set that
#      disagree on column count, in BOTH directions) are the ones this work turns on.
#   2. the student harness on its new DEFAULTS -- no --corpus, no --val -- which must pick
#      the two-condition corpus and the two-condition validation set by itself.
#   3. the architecture loop under --task yeast with NO --n_out and NO --val_cache, which
#      must become a 2-output run because the POOL says so.
#   4. the single-condition path, unchanged, so "both remain supported" is a measurement.
#   5. yd207_check.py and ar195_verify.py on what was written -- from the artefacts, never
#      from this launcher, which is the rule six silently-wrong settings were caught by.
#
# ONE MIG SLICE, not a card: the architecture wave owns every full GPU (slow_nice at its
# MaxJobsPU of 40, default at its 8), migq's 28 H100-NVL 1g.12gb slices are otherwise idle,
# and a verification run is exactly what they are for. migq refuses the `mig` QOS itself, and
# fast/default are at their GPU cap under cshlsbs, so this runs under koolab/bio_ai.
#SBATCH --job-name=yd207v
#SBATCH --partition=migq
#SBATCH --account=koolab
#SBATCH --qos=bio_ai
#SBATCH --gres=gpu:nvidia_h100_nvl_1g.12gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --exclude=bamgpu23
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/yd207v_%j.log
set -uo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
cd "$REPO"
export PYTHONPATH="$PWD:$PWD/experiments" MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp
mkdir -p /tmp/$USER/mpl /tmp/$USER/tmp "$KOO/outputs/yd207"
OUT="$KOO/outputs/yd207"
PAIR=outputs/yeast_corpus/pair_GluGly_d30000.npz
PAIRVAL=outputs/yeast_corpus/val_glugly20k.npz
SINGLE=outputs/yeast_corpus/random_d30000.npz
SINGLEVAL=outputs/yeast_corpus/val_dream20k.npz
nvidia-smi --query-gpu=name --format=csv,noheader || true
fail=0

echo "############ 0. THE SHAPES, read off the files ############"
.venv/bin/python -I - <<'PY' 2>&1 || fail=1
import numpy as np
for p in ("outputs/yeast_corpus/pair_GluGly_d30000.npz",
          "outputs/yeast_corpus/pair_GluGly_d600000.npz",
          "outputs/yeast_corpus/val_glugly20k.npz",
          "outputs/yeast_corpus/random_d600000.npz",
          "outputs/yeast_corpus/val_dream20k.npz"):
    z = np.load(p, allow_pickle=True)
    y = z["oracle_labels"]
    print(f"  {p:48s} {str(y.shape):16s} stamp={str(z['label_id'])}")
PY

echo "############ 1. REFUSALS (each must exit non-zero) ############"
run_must_fail () {
  local what="$1"; shift
  echo "--- $what ---"
  "$@" 2>&1 | tail -5
  if [ "${PIPESTATUS[0]}" -eq 0 ]; then echo "FAIL: accepted: $what"; fail=1; fi
}
run_must_fail "two-condition corpus, SINGLE-condition validation set" \
  .venv/bin/python -m albench.arch_search.arch_autoresearch --task yeast \
    --reservoir_cache "$PAIR" --val_cache "$SINGLEVAL" --D 30000 \
    --out_dir "$OUT/refuse_a" --rounds 1 --per_round 1
run_must_fail "single-condition corpus, TWO-condition validation set" \
  .venv/bin/python -m albench.arch_search.arch_autoresearch --task yeast \
    --reservoir_cache "$SINGLE" --val_cache "$PAIRVAL" --D 30000 \
    --out_dir "$OUT/refuse_b" --rounds 1 --per_round 1
run_must_fail "--n_out 1 on a two-column pool" \
  .venv/bin/python -m albench.arch_search.arch_autoresearch --task yeast \
    --reservoir_cache "$PAIR" --val_cache "$PAIRVAL" --n_out 1 --D 30000 \
    --out_dir "$OUT/refuse_c" --rounds 1 --per_round 1
run_must_fail "human --flank_ctx on a yeast run" \
  .venv/bin/python -m albench.arch_search.arch_autoresearch --task yeast \
    --reservoir_cache "$PAIR" --val_cache "$PAIRVAL" --flank_ctx 20 --shift_max 10 \
    --D 30000 --out_dir "$OUT/refuse_d" --rounds 1 --per_round 1
run_must_fail "a HUMAN oracle_v3 pool on the yeast path" \
  .venv/bin/python -m albench.arch_search.arch_autoresearch --task yeast \
    --reservoir_cache outputs/grid_pools/k562_nested/genomic_d30000.npz \
    --val_cache "$PAIRVAL" --D 30000 --out_dir "$OUT/refuse_e" --rounds 1 --per_round 1
run_must_fail "bench33 with a mismatched --val" \
  .venv/bin/python scripts/yeast/bench33_yeast.py --D 30000 --arch dream_rnn --cfg smoke \
    --seeds 0=1 --val "$SINGLEVAL" --out-root "$OUT/refuse_f"

echo "############ 2. STUDENT HARNESS ON ITS DEFAULTS (no --corpus, no --val) ############"
.venv/bin/python scripts/yeast/bench33_yeast.py \
  --D 30000 --arch dream_rnn --cfg smoke --seeds 0=123456 \
  --out-root "$OUT/bench_pair" 2>&1 | tail -20
[ "${PIPESTATUS[0]}" -eq 0 ] || { echo "FAIL: bench33 default (two-condition)"; fail=1; }

echo "############ 3. SINGLE-CONDITION, still supported ############"
.venv/bin/python scripts/yeast/bench33_yeast.py \
  --D 30000 --arch dream_rnn --cfg smoke --seeds 0=123456 --family random \
  --out-root "$OUT/bench_single" 2>&1 | tail -20
[ "${PIPESTATUS[0]}" -eq 0 ] || { echo "FAIL: bench33 single-condition"; fail=1; }

echo "############ 4. THE ARCHITECTURE LOOP, two conditions, nothing told to it ############"
# No --n_out and no --val_cache: the POOL decides the condition count and the validation set
# follows it. If either default is wrong this run is single-condition and yd207_check says so.
export LLM_MODEL="${LLM_MODEL:-claude-opus-4-5}"
export PATH="/grid/wsbs/home_norepl/christen/.local/bin:$PATH"
export CLAUDE_BIN=/grid/wsbs/home_norepl/christen/.local/bin/claude
command -v claude >/dev/null || { echo "yd207: claude CLI not on PATH"; fail=1; }
export AL_RC_MODE=aug AL_ONECYCLE_FULL=1
.venv/bin/python -u -m albench.arch_search.arch_autoresearch \
  --task yeast --reservoir_cache "$PAIR" --D 30000 \
  --out_dir "$OUT/cell_yeast_glugly" \
  --rounds 3 --per_round 4 --max_params 60000000 --elites 0 --resume \
  --model_max_min 15
rc=$?; echo "arch loop rc=$rc"; [ $rc -eq 0 ] || fail=1

echo "############ 5. READ IT BACK OUT OF THE ARTEFACTS ############"
.venv/bin/python scratchpad/dec24/yd207_check.py "$OUT/bench_pair" --n_out 2 || fail=1
.venv/bin/python scratchpad/dec24/yd207_check.py "$OUT/bench_single" --n_out 1 || fail=1
.venv/bin/python scratchpad/dec24/yd207_check.py "$OUT/cell_yeast_glugly" --n_out 2 || fail=1
.venv/bin/python scratchpad/dec23/ar195_verify.py "$OUT/cell_yeast_glugly" --n_out 2 \
  --rounds 3 --per_round 4 --elites 0 || fail=1
# ^ These MUST track the loop's own --rounds/--per_round above. They did not: the loop was
# raised from 2x3 to 3x4 and this line was left behind, so ar195_verify correctly reported
# `rounds=3 wanted 2` against a cell that was exactly what the loop asked for. That is the
# tool doing its job -- §1.6 is a whole section about the launcher and the artefact drifting
# apart, and the launcher was the one that was wrong. Recorded rather than quietly fixed,
# because a verifier that cries wolf gets ignored, and the wolf here was the sbatch.

echo "yd207 verification fail=$fail"
exit $fail
