#!/bin/bash
# w340 corpus: build the Glu/Gly pair corpus at the scale the library will actually be
# deployed at, without disturbing the rungs that live jobs are training on right now.
#
# THE GAP. The largest pair_GluGly_d*.npz on disk is d600000. The Glu&Gly intersection is
# 1,013,124 sequences -- the TRUE intersection of 31,349,363 glucose and 14,829,339 glycerol
# unique rows, so pair_GluGly.tsv is not a capped subset, it is all of it. Every yeast size
# claim in the study therefore stops 40% short of the deployment scale, and the yeast ladder
# (one fixed architecture, one fixed 50k test set) says that is where the gain is: mean r
# 0.8406 at 100k, 0.8803 at 300k, 0.9177 at 1M, with r_diff 0.206 -> 0.334.
#
# WHY GLU/GLY AND NOT GAL/GLY. Measured at matched n=1,013,124: between-condition r 0.780 vs
# 0.888, var(diff) 7.77 vs 4.18, like-for-like recovered contrast 0.629 vs 0.449 (1.40x).
# Both pairs pass the normalisation check (sd ratios within 3%, and the shared glycerol column
# is byte-identical across both files on all 768,236 overlapping sequences), so the difference
# is the biology and not the processing. Gal/Gly reaches 6.6M rows and is the only route past
# 1M, but at matched n it carries less contrast, and contrast is the deliverable.
#
# THE CEILING IS NOT 1,013,124 AND THIS JOB WILL SAY SO. 22,000 rows are held off the tail of
# the shuffled pool as the validation candidate block, so the largest TRAINING corpus is
# ~991,000. The sizes below are requested generously; build_yeast_corpus.py prints and skips
# any that do not fit rather than silently truncating, so the log records the real ceiling.
#
# WHY THIS BUILDS INTO A NEW DIRECTORY. $K/w300/repo/outputs/yeast_corpus is open right now by
# 12 running architecture-search jobs. The build is deterministic under seed 42 and SHOULD
# reproduce d30k/d100k/d300k/d600k byte for byte -- but "should" is the word that precedes
# every silent bug in this repo. So it is written somewhere else, compared row for row against
# both existing copies, and only then installed, and the install adds the new large rungs
# without rewriting a file any running job has open.
#
#SBATCH --job-name=w340c
#SBATCH --partition=cpuq
#SBATCH --qos=cpuq_base
#SBATCH --cpus-per-task=4
#SBATCH --mem=120G
#SBATCH --time=10:00:00
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/%x_%j.log
set -uo pipefail

K=/grid/koo/home/christen/nov25_extra
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
SNAP=$K/w300/repo
NEW=$K/yeast_corpus_1m
PAIR=$K/yeast_deboer/pair_GluGly.tsv

cd "$REPO" || exit 1
export PYTHONPATH="$REPO:$REPO/experiments" MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp
mkdir -p /tmp/$USER/mpl /tmp/$USER/tmp "$NEW" || exit 1
PY=$REPO/.venv/bin/python
[ -x "$PY" ] || { echo "w340c: venv python missing at $PY"; exit 1; }
[ -s "$PAIR" ] || { echo "w340c: pair tsv missing: $PAIR"; exit 1; }
fail=0

echo "############ 1. build, seed 42, sizes requested past the ceiling on purpose ############"
# --val-size/--val-margin/--seed are the SAME values the existing rungs were built with. They
# are not tuning knobs here: changing any of them changes the permutation and every existing
# rung stops being a prefix. The point of this build is that they do not change.
"$PY" scripts/yeast/build_yeast_corpus.py --what pair \
  --pair-file "$PAIR" \
  --out-dir "$NEW" \
  --sizes 30000,100000,300000,600000,900000,975000,990000,1000000,1013124 \
  --val-size 20000 --val-margin 2000 --seed 42
[ $? -eq 0 ] || { echo "FAIL: build"; fail=1; }

echo
echo "############ 2-4. is it an EXTENSION of what is already on disk? ############"
"$PY" -I "$K/w340/w340_verify_corpus.py" "$NEW" "$REPO/outputs/yeast_corpus" "$SNAP/outputs/yeast_corpus"
[ $? -eq 0 ] || { echo "FAIL: verify"; fail=1; }

echo
echo "############ 5. the split audit: exact AND one-substitution, on the REUSED val ############"
# Against the EXISTING val_glugly20k.npz, not the freshly written one -- the brief asks that
# the set every earlier yeast run was selected on be re-audited against the new pool, and
# auditing the new copy would only prove the build is self-consistent. An 80-mer has 4^80
# neighbours, so a one-substitution hit is never a chance collision at this scale; it is a
# real near-duplicate oligo in the de Boer library, and a student that has seen one has half
# memorised the validation row. An exact-match test alone passes a contaminated split.
BIG=$(ls "$NEW"/pair_GluGly_d*.npz 2>/dev/null | sed 's/.*_d\([0-9]*\)\.npz/\1 &/' | sort -rn | head -1 | cut -d' ' -f2)
echo "largest new corpus: $BIG"
[ -n "$BIG" ] || { echo "FAIL: no corpus to audit"; fail=1; }
if [ -n "$BIG" ]; then
  "$PY" scripts/yeast/audit_split.py \
    --corpus "$BIG" \
    --val "$REPO/outputs/yeast_corpus/val_glugly20k.npz" \
    --out "$K/w340/split_pair_full.json"
  [ $? -eq 0 ] || { echo "FAIL: split audit (exact or one-substitution overlap)"; fail=1; }
fi

echo
echo "############ 6. install -- ADD the new rungs, never rewrite an open one ############"
if [ "$fail" = "0" ]; then
  n_installed=0
  for p in "$NEW"/pair_GluGly_d*.npz; do
    b=$(basename "$p")
    for dest in "$REPO/outputs/yeast_corpus" "$SNAP/outputs/yeast_corpus"; do
      if [ -e "$dest/$b" ]; then
        echo "  keep existing (verified identical above): $dest/$b"
      else
        cp -n "$p" "$dest/$b" && { echo "  installed: $dest/$b"; n_installed=$((n_installed+1)); }
      fi
    done
  done
  echo "  installed $n_installed new corpus files (denominator: $(ls "$NEW"/pair_GluGly_d*.npz | wc -l) built x 2 destinations)"
else
  echo "  NOT installing: an earlier section failed, and a corpus that failed its own audit"
  echo "  must not reach the directory the training jobs read."
fi

echo "w340c fail=$fail"
exit $fail
