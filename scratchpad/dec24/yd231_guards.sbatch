#!/bin/bash
# yd231: the new label-source guards, plus the real per-column variances. CPU only --
# every refusal here fires before a sequence is encoded, which is the property being
# checked as much as the refusal itself.
#SBATCH --job-name=yd231g
#SBATCH --partition=cpuq
#SBATCH --qos=cpuq_base
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --exclude=bamgpu23
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/yd231g_%j.log
set -uo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
cd "$REPO"
export PYTHONPATH="$PWD:$PWD/experiments" MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp
mkdir -p /tmp/$USER/mpl /tmp/$USER/tmp
fail=0

echo "############ A. the loaders and the variances ############"
.venv/bin/python scratchpad/dec24/yd231_guards.py || fail=1

echo
echo "############ B. the CLIs refuse, each before a GPU is touched ############"
run_must_fail () {
  local what="$1"; shift
  echo "--- $what ---"
  "$@" 2>&1 | tail -4
  if [ "${PIPESTATUS[0]}" -eq 0 ]; then echo "FAIL: accepted: $what"; fail=1; fi
}
run_must_fail "arch loop: --label_source oracle against the measured default corpus" \
  .venv/bin/python -m albench.arch_search.arch_autoresearch --task yeast \
    --label_source oracle --D 30000 --out_dir /tmp/$USER/yd231_a --rounds 1 --per_round 1
run_must_fail "arch loop: --label_source on the HUMAN path" \
  .venv/bin/python -m albench.arch_search.arch_autoresearch --task k562 \
    --label_source measured --reservoir_cache outputs/grid_pools/k562_nested/genomic_d30000.npz \
    --D 30000 --out_dir /tmp/$USER/yd231_b --rounds 1 --per_round 1
run_must_fail "arch loop: --task k562 with no --reservoir_cache" \
  .venv/bin/python -m albench.arch_search.arch_autoresearch --task k562 \
    --D 30000 --out_dir /tmp/$USER/yd231_c --rounds 1 --per_round 1
run_must_fail "arch loop: an ORACLE yeast pool with the MEASURED validation set, no flag" \
  .venv/bin/python -m albench.arch_search.arch_autoresearch --task yeast \
    --label_source oracle \
    --reservoir_cache outputs/grid_pools/yeast_raw/random__g42__27f70532c1.npz \
    --D 30000 --out_dir /tmp/$USER/yd231_d --rounds 1 --per_round 1
run_must_fail "bench33: --label-source oracle against the measured default corpus" \
  .venv/bin/python scripts/yeast/bench33_yeast.py --D 30000 --arch dream_rnn --cfg smoke \
    --seeds 0=1 --label-source oracle --out-root /tmp/$USER/yd231_e

echo
echo "############ C. the DEFAULT corpus is resolved with no --reservoir_cache ############"
# It cannot get as far as training without an LLM, so what is checked is the line the loop
# prints before it proposes anything: which corpus, which labels, which validation set.
# The loop exits non-zero once it reaches the proposer without an LLM, and under
# `set -o pipefail` that status is the PIPELINE's however well grep did -- which is how the
# first run of this job reported "printed none of the provenance lines" directly underneath
# the four lines it had printed. Capture first, grep the file.
.venv/bin/python -m albench.arch_search.arch_autoresearch --task yeast \
  --D 30000 --out_dir /tmp/$USER/yd231_f --rounds 1 --per_round 1 --no_test_sets \
  > /tmp/$USER/yd231_f.log 2>&1
for pat in "reservoir_cache not given" "labels=deboer_measured (measured)" \
           "loss standardisation: per-condition weights" "two-condition run"; do
  if grep -qF "$pat" /tmp/$USER/yd231_f.log; then
    echo "  ok   printed: $(grep -m1 -F "$pat" /tmp/$USER/yd231_f.log | sed 's/^ *//')"
  else
    echo "  FAIL not printed: $pat"; fail=1
  fi
done
echo "  (the loop then needs an LLM to propose; only its data path is checked here)"
cat /tmp/$USER/yd231_f/label_source.json 2>/dev/null || { echo "FAIL: no label_source.json"; fail=1; }
cat /tmp/$USER/yd231_f/loss_standardize.json 2>/dev/null || { echo "FAIL: no loss_standardize.json"; fail=1; }

echo
echo "############ D. a run cannot change label source inside one out_dir ############"
run_must_fail "arch loop: a MIXED-source run added to a measured out_dir" \
  .venv/bin/python -m albench.arch_search.arch_autoresearch --task yeast \
    --label_source oracle --mixed_label_sources \
    --reservoir_cache outputs/grid_pools/yeast_raw/random__g42__27f70532c1.npz \
    --D 30000 --out_dir /tmp/$USER/yd231_f --rounds 1 --per_round 1 --no_test_sets

echo
echo "############ E. a pre-flag cell is not resumed with the new loss ############"
# A directory from before 2026-12-24 holds models trained with the plain MSE and no
# loss_standardization key to say so, and loss_standardize.json cannot speak for it. The
# stand-in below is exactly that: one meta, no key.
rm -rf /tmp/$USER/yd231_g && mkdir -p /tmp/$USER/yd231_g
printf '%s\n' '{"model_id":"r00_arch_00","strategy":"arch_search","val_pearson":0.5}' \
  > /tmp/$USER/yd231_g/r00_arch_00_meta.json
run_must_fail "arch loop: resuming a pre-flag cell with the standardised loss" \
  .venv/bin/python -m albench.arch_search.arch_autoresearch --task yeast --D 30000 \
    --out_dir /tmp/$USER/yd231_g --rounds 1 --per_round 1 --no_test_sets
# ... and the documented way out must actually get past it.
.venv/bin/python -m albench.arch_search.arch_autoresearch --task yeast --D 30000 \
  --loss_standardize off --out_dir /tmp/$USER/yd231_g --rounds 1 --per_round 1 \
  --no_test_sets > /tmp/$USER/yd231_g.log 2>&1
if grep -q "from before the loss was standardisable" /tmp/$USER/yd231_g.log; then
  echo "  FAIL --loss_standardize off did not get past the pre-flag guard"; fail=1
else
  echo "  ok   --loss_standardize off continues the cell as it was: $(grep -m1 'loss standardisation' /tmp/$USER/yd231_g.log | sed 's/^ *//')"
fi

echo "yd231 fail=$fail"
exit $fail
