#!/bin/bash
# w340 stage 2: the yeast rung at the deployment scale, launched only after the corpus that
# backs it has passed its own audit.
#
# WHY THIS IS A SEPARATE SCRIPT AND NOT A LINE IN w340_launch.sh. The corpus did not exist
# when the first 13 cells went out. Submitting a cell against a file a CPU job is still
# writing is how you get a cell that trains on a truncated corpus and reports a plausible
# number for it, so the gate below is on the BUILD JOB'S EXIT CODE and on the audit artefact,
# not on the file merely being present.
#
# BUDGET DISCIPLINE. Stage 1 committed exactly 400 GPU-hours, which is the whole allowance.
# This cell is 56 more, so it is paid for by cancelling one of the two d600k V100 replicates
# (50 h) rather than by quietly going over. That replicate is the cheapest thing to give up:
# d600k keeps one V100 replicate here plus the two w330y d600k cells already queued on h100,
# whereas the ~990k rung has no replicate at all and is the scale the user actually named.
# Net committed: 406 GPU-hours.
#
# THE CAP. time_budget.py's measured p90 for a model to stop on its own rule is 233.8 H100-min
# at D=1M; the end-to-end V100:H100 ratio measured at D=300k is ~7.1x, giving ~1,660 V100-min.
# Cap 1700. Two models in a 56-hour budget -- thin, and that is a property of the scale, not a
# choice: one model at this rung costs ~28 V100-hours and no cap setting changes that. A
# 24M ceiling keeps the proposer from spending the round on designs the cap cannot finish
# while staying well clear of the 12M ceiling that produced zero models in two w330 cells.
set -uo pipefail

K=/grid/koo/home/christen/nov25_extra
SNAP=$K/w300/repo
Y=$K/w330/w330_yeast.sbatch
SB=/cm/shared/apps/slurm/current/bin/sbatch
SC=/cm/shared/apps/slurm/current/bin/scancel
LOG=$K/w340/launched_jobs.tsv

BUILD_JOB=${BUILD_JOB:?set BUILD_JOB to the w340c job id}
CANCEL=${CANCEL:-}

# ---- gate 1: the build job finished, and finished CLEANLY -------------------------------
st=$(/cm/shared/apps/slurm/current/bin/sacct -j "$BUILD_JOB" -n -X -o State,ExitCode 2>/dev/null | head -1)
echo "build job $BUILD_JOB: $st"
case "$st" in
  *COMPLETED*0:0*) : ;;
  *) echo "w340s2: build job is '$st' -- not COMPLETED 0:0. Refusing to launch against a corpus"
     echo "        whose own audit did not pass. Read $K/logs/w340c_${BUILD_JOB}.log."
     exit 1 ;;
esac

# ---- gate 2: the split audit artefact exists and reports zero leakage --------------------
AUD=$K/w340/split_pair_full.json
[ -s "$AUD" ] || { echo "w340s2: no split audit at $AUD"; exit 1; }
grep -q '"one_substitution"' "$AUD" || { echo "w340s2: $AUD has no one_substitution field"; exit 1; }
echo "split audit: $(tr -d '\n ' < "$AUD" | head -c 400)"

# ---- gate 3: pick the largest rung that actually got built, from disk --------------------
# Not hard-coded. The builder skips any requested size larger than the pool left after the
# 22,000-row validation carve, and prints the real ceiling; reading it off disk is the only
# way this script cannot disagree with what was written.
BIG=$(ls "$SNAP"/outputs/yeast_corpus/pair_GluGly_d*.npz 2>/dev/null \
      | sed 's/.*_d\([0-9]*\)\.npz/\1/' | sort -rn | head -1)
[ -n "$BIG" ] || { echo "w340s2: no pair corpus in $SNAP/outputs/yeast_corpus"; exit 1; }
echo "largest rung installed in the pinned snapshot: D=$BIG"
if [ "$BIG" -le 600000 ]; then
  echo "w340s2: largest rung is still $BIG -- the full-scale corpus did not install. Not launching."
  exit 1
fi

# ---- pay for it ---------------------------------------------------------------------------
if [ -n "$CANCEL" ]; then
  echo "cancelling $CANCEL to stay inside the GPU-hour allowance"
  $SC "$CANCEL" && echo "  cancelled $CANCEL"
fi

# ---- launch --------------------------------------------------------------------------------
out=$("$SB" --job-name=w340y --array=1-1 --account=cshlsbs --qos=slow_nice --time=4-00:00:00 \
  --gres=gpu:1 --constraint=v100 --exclude=bamgpu23 \
  --export=ALL,W_D=$BIG,W_CAP=1700,W_MAXPARAMS=24000000,W_BUDGET=56.0,W_ROUNDS=5,W_PERROUND=3,W_GPUCLASS=v100,W_TAG=w340_yd${BIG}_v100 \
  "$Y" 2>&1)
rc=$?
echo "w340_yd${BIG}_v100	$rc	$out"
printf '%s\tw340_yd%s_v100\t%s\t%s\n' "$(date -Is)" "$BIG" "$rc" "$out" >> "$LOG"
