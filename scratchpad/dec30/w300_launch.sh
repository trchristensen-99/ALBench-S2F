#!/bin/bash
# w300 LAUNCH -- six submissions across four lanes, three axes, two organisms.
#
# Run this from a login node (it only calls sbatch; every submission is a job).
#   bash w300_launch.sh          # submit
#   DRYRUN=1 bash w300_launch.sh # print the sbatch lines and submit nothing
#
# =========================================================================================
# WHY THESE AXES AND NOT OTHERS. Three options that look obvious are measured dead and are
# deliberately absent:
#   * EvoLoop -- 41 designs, five arms, 3,953 V100-min, 0 clearing the quality bar, and
#     incumbent + one-per-arm at -0.0002. Two independent readouts agree. Not relaunched.
#   * Proposer prompt/context/framing arms -- null on BOTH organisms (human loop-shape moved
#     residual correlation -0.0005; the yeast five-arm test separated no arm and left the best
#     single model in the PLACEBO). Not relaunched; instead HELD FIXED so the axes below are
#     not confounded by it.
#   * A contrast-SELECTING yeast search -- `val_contrast_recovered` is stamped per model but
#     `score` is val Pearson only, with no flag. Making contrast the objective means editing
#     pinned code, which is what the pin exists to prevent. Contrast is read out post hoc.
#
# What is launched instead, one axis each:
#   w310  TRAINING SIZE   yeast D=100k (never searched) vs a matched D=30k control
#   w320  TIME BUDGET     human >=10M parameter band with a cap big enough to finish
#   w320  CORPUS          the same human search on genomic / random / mutagenesis
#
# =========================================================================================
# LANES. Measured limits (sacctmgr, checked at launch):
#   fast       prio 4000   4 h    h100=2  v100=2   8 jobs
#   bio_ai     prio 3000   2 d    h100=20 v100=30  8 jobs    (--account=koolab)
#   default    prio 1000  12 h    h100=4  v100=4   8 jobs
#   slow_nice  prio  100  30 d    gpu=40 untyped  40 jobs    preemptible
#
# Nothing is pinned to one lane: bio_ai takes 6 jobs, slow_nice 4, default 2, and the preflight
# runs in fast. If bio_ai fills, the slow_nice half still delivers both organisms and both
# axes. EVERY submission sets --qos and --time in the same breath, because a TimeLimit above a
# QoS MaxWall parks the job on QOSMaxWallDurationPerJobLimit and reads exactly like ordinary
# queueing -- that has cost this project three incidents.
#
# UNTYPED --gres plus --constraint everywhere, never --gres=gpu:v100:1: a TYPED request charges
# the per-type counter, while the untyped form charges gres/gpu and MaxJobsPU is what actually
# binds on slow_nice.
set -uo pipefail
K=/grid/koo/home/christen/nov25_extra
W=$K/w300
SB=/cm/shared/apps/slurm/current/bin/sbatch
[ -x "$SB" ] || { echo "w300_launch: sbatch not found at $SB"; exit 1; }
[ -d "$W/repo" ] || { echo "w300_launch: snapshot missing at $W/repo -- run w300_snapshot.sbatch first"; exit 1; }
[ -s "$W/PINNED_SHA" ] || { echo "w300_launch: no PINNED_SHA -- the snapshot job did not finish"; exit 1; }

POOLS=$K/pools_multicell
CTX=$K/bin
LOG=$W/launched_jobs.tsv

sub() { # sub <label> <sbatch args...>
  local label="$1"; shift
  if [ -n "${DRYRUN:-}" ]; then echo "DRYRUN $label: $SB $*"; return 0; fi
  local out; out=$("$SB" "$@" 2>&1)
  local rc=$?
  if [ $rc -ne 0 ]; then
    # A refused submission must be loud. DenyOnLimit is set on every QoS here, so an over-limit
    # request is REJECTED at submit rather than held -- which is good, provided anyone reads it.
    echo "FAILED  $label: $out"
    return 1
  fi
  local jid; jid=$(echo "$out" | grep -oE '[0-9]+$')
  echo "$label	$jid	$(date -Is)" >> "$LOG"
  echo "OK      $label -> job $jid"
}

echo "=== w300 launch  (snapshot sha $(cat "$W/PINNED_SHA")) ==="

# -----------------------------------------------------------------------------------------
# w310 -- AXIS: TRAINING SIZE (yeast)
# -----------------------------------------------------------------------------------------
# (A) D=100k on H100, bio_ai. The main event: a yeast search at a size that has never been
# searched. cap 60 min = the EQUAL-CENSORING cap (62% of models complete, matching the 62%
# observed at D=30k), so this is not secretly a truncation comparison. budget 12.0 h is sized
# to deliver ~15 models -- the same median the D=30k cells delivered, not more, because
# cell-best is a MAX over a cell's models.
sub "w310 yeast d100k h100 bio_ai x3" \
  --account=koolab --qos=bio_ai --time=20:00:00 \
  --array=1-3 --gres=gpu:1 --constraint=h100 \
  --export=ALL,W_D=100000,W_CAP=60,W_BUDGET=12.0,W_ROUNDS=5,W_PERROUND=4,W_GPUCLASS=h100,W_TAG=w310_d100k_h100 \
  "$W/w300_yeast_size.sbatch"

# (B) D=100k on V100, slow_nice. LANE INSURANCE: H100s are contended (0 free, 77 running jobs
# cluster-wide at launch) while ~33 V100s idle. cap 240 min = 4x, the tb253 yeast-measured
# factor covering the slowest family (dream_rnn 4.29x), NOT GPU_FACTORS' human-derived 5.0x.
# A V100 cell buys ~0.37 models/wall-hour against an H100's ~1.5, so this is a top-up, not the
# main wave -- but if bio_ai never schedules, the D=100k result still lands.
sub "w310 yeast d100k v100 slow_nice x2" \
  --account=cshlsbs --qos=slow_nice --time=40:00:00 \
  --array=1-2 --gres=gpu:1 --constraint=v100 \
  --export=ALL,W_D=100000,W_CAP=240,W_BUDGET=24.0,W_ROUNDS=5,W_PERROUND=4,W_GPUCLASS=v100,W_TAG=w310_d100k_v100 \
  "$W/w300_yeast_size.sbatch"

# (C) D=30k on H100, default lane. THE CODE-DRIFT CONTROL, and it is exactly the original y230
# H100 configuration (cap 20 min, budget 5.0 h) -- the only difference from the 33 existing
# D=30k cells is the snapshot. The 39 y230/y230v cells were built on 66b8608, which stamps
# neither `D` nor `shift_max_used`; this wave needs both, so it runs on w300 instead, and
# 4538d7aa's log contains "Measure, rather than assume, what the two column-0 definitions
# cost", i.e. yeast column-0 handling moved. Without this control a D=30k-vs-D=100k difference
# could be code drift. 5.0 h fits the 12 h `default` wall with room to spare.
sub "w310 yeast d30k h100 default x2 (code-drift control)" \
  --account=cshlsbs --qos=default --time=11:30:00 \
  --array=1-2 --gres=gpu:1 --constraint=h100 \
  --export=ALL,W_D=30000,W_CAP=20,W_BUDGET=5.0,W_ROUNDS=5,W_PERROUND=4,W_GPUCLASS=h100,W_TAG=w310_d30k_h100 \
  "$W/w300_yeast_size.sbatch"

# -----------------------------------------------------------------------------------------
# w320 -- AXES: TIME BUDGET (genomic) and CORPUS (random, mutagenesis)
# -----------------------------------------------------------------------------------------
# (D) genomic D=300k, bio_ai. THE CAPACITY WAVE. --base_cap_min 170 against a measured need of
# 117 min: the module under-recommends by ~1.42x at this size (its own docstring puts the p90
# need at 831 min against 587 recommended), and a real ar195 12.5M model given exactly the
# D-scaled budget still stopped at 57/100 epochs with stop_reason=time_cap. 4x3 = 12 models at
# 170 min = 34 h + proposer, inside the 48 h bio_ai wall with margin.
sub "w320 human genomic d300k h100 bio_ai x3 (time budget)" \
  --account=koolab --qos=bio_ai --time=46:00:00 \
  --array=1-3 --gres=gpu:1 --constraint=h100 \
  --export=ALL,W_D=300000,W_POOL=$POOLS/genomic_d300000.multicell.npz,W_CTX=$CTX/ar195_ctx_cp_genomic_300000.txt,W_CORPUS=genomic,W_BASECAP=170,W_BUDGET=36.0,W_ROUNDS=4,W_PERROUND=3,W_GPUCLASS=h100,W_AXIS=time_budget \
  "$W/w300_human_capacity.sbatch"

# (E,F) random and mutagenesis D=300k, slow_nice. THE CORPUS AXIS: identical to (D) except
# --reservoir_cache and the matched ar195 context file. Memory's standing result is that
# picking the reservoir is worth ~4x picking the acquisition rule; what has never been asked is
# whether the best ARCHITECTURE is corpus-transferable or has to be chosen per corpus.
# slow_nice's 30-day wall means the 36 h budget is never the binding constraint, and --requeue
# plus the USR1 trap means preemption resumes rather than restarts.
for corpus in random mutagenesis; do
  sub "w320 human $corpus d300k h100 slow_nice x1 (corpus)" \
    --account=cshlsbs --qos=slow_nice --time=72:00:00 \
    --array=1-1 --gres=gpu:1 --constraint=h100 \
    --export=ALL,W_D=300000,W_POOL=$POOLS/${corpus}_d300000.multicell.npz,W_CTX=$CTX/ar195_ctx_cp_${corpus}_300000.txt,W_CORPUS=$corpus,W_BASECAP=170,W_BUDGET=36.0,W_ROUNDS=4,W_PERROUND=3,W_GPUCLASS=h100,W_AXIS=corpus \
    "$W/w300_human_capacity.sbatch"
done

echo
echo "=== projected GPU-hours (budget cap ~400) ==="
echo "  w310 yeast d100k h100  3 x 12.0 h =  36"
echo "  w310 yeast d100k v100  2 x 24.0 h =  48"
echo "  w310 yeast d30k  h100  2 x  5.0 h =  10"
echo "  w320 human genomic     3 x 36.0 h = 108"
echo "  w320 human random      1 x 36.0 h =  36"
echo "  w320 human mutagenesis 1 x 36.0 h =  36"
echo "  ------------------------------------------"
echo "  TOTAL                               274 GPU-h  (budgets are CAPS; cells stop early)"
echo
echo "launched jobs recorded in $LOG"
