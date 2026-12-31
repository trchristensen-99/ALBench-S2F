#!/bin/bash
# w340 -- FILL THE IDLE V100s AT THE DEPLOYMENT SCALES, WITH CAPS SIZED FROM THE MEASURED TABLE.
#
# WHY THIS WAVE EXISTS. At 2026-12-31T15:10Z the cluster was 9 jobs running / 5 pending with
# 35 of 56 V100s free and 0 of 68 H100s free. Every pending job of ours (w320 x3 arrays,
# w330y x2 arrays) carries `Features=h100`, so none of them could start: the whole backlog was
# queued against the one class that had nothing free. This wave is V100-pinned so that it can
# start now, plus one H100 cell for the human deployment scale where V100 is not affordable.
#
# ---------------------------------------------------------------------------------------
# CAP SIZING. Not guessed -- read off albench/core/time_budget.py, whose constants come from
# 17,326 stored model metas (scripts/analysis/cap_audit.py, repaired 2026-12-27). p90 minutes
# for a model to stop on its OWN rule:
#
#       D        H100     V100
#       100k     28.9     90.1
#       300k     68.2    193.6   (the repaired audit puts the real V100 p90 at 831 min)
#       600k    145.3        -
#       1M      233.8        -
#
# Two corrections in that file matter here and are applied below:
#   1. The V100:H100 factor is 5.0 PER EPOCH (measured at D=75k and D=300k, 5.02x and 4.94x),
#      and ~7.1x END TO END at D=300k. The end-to-end number is the one a wall cap must cover.
#   2. MINUTES_AT_REFERENCE_D = 45 is itself low: the audit's p90 V100 need at D=300k is
#      831 min against the 587 the module recommends.
#
# So the V100 caps below are set from p90(H100) x 7.1, rounded up:
#       d100k  28.9 x 7.1 =  205 min  -> cap 500   (2.4x headroom)
#       d300k  68.2 x 7.1 =  484 min  -> cap 900   (1.9x; the audit's own 831 fits)
#       d600k 145.3 x 7.1 = 1031 min  -> cap 1500  (1.5x)
#
# WHY THE CAPS ARE LONG AND NOT MODEST. w320 raised its cap 117 -> 170 base-min and at n=3
# models looked fixed (0% truncated); at n=26 it is 53% truncated, essentially unchanged from
# ar195's 56.7%. A small step is indistinguishable from no step. w330, at 600-1200 min, is
# 11% truncated at n=18. The long caps are the ones that demonstrably work, so every cell here
# is in the 450-1500 min band rather than the 170-240 band that did not.
#
# WHY max_params RISES WITH THE CAP. w330/fix_v100.sh had to cancel and resubmit two cells
# that produced ZERO models: 5 of 5 and 7 of 7 proposals discarded against a 12M ceiling, one
# of them 1.4% over. A proposer told it has 450-1500 minutes designs 12-95M models, so a
# ceiling that does not move with the cap spends the whole round budget on rejections. Every
# ceiling below is >= 16M.
#
# BUDGET COHERENCE. budget_hours is set so each cell gets >= 2 models past its own cap
# (cell-best is a MAX over the cell's models, so a longer cap that buys only one model is a
# worse cell, not a better one). Totals, as submitted:
#
#   yeast d600k v100  x2 @ 50h = 100     yeast d300k slow x3 @ 30h = 90
#   yeast d100k slow  x3 @ 20h =  60     yeast d300k bioai x2 @ 30h = 60
#   yeast d100k def   x2 @ 11h =  22     human 1M core h100 x1 @ 68h = 68
#                                        ------------------------------------
#                                        400 GPU-hours, 13 jobs, 12 of them startable on V100
#
# WHAT I DID NOT DO, AND WHY. Human at D=1,000,000 on V100 is not affordable and I am not
# pretending otherwise. w320 at D=300k runs an effective 439 H100-min cap and is 53%
# truncated with a 40M ceiling; scaling that D^0.87 to 1M is ~1,270 H100-min just to hold the
# truncation constant, and x5 for V100 is ~106 GPU-hours per model. The single human 1M cell
# is therefore H100-pinned on slow_nice (30-day wall, PreemptMode=OFF here, 0 preempted jobs
# since November) and will start as H100s free rather than racing for them now.
#
# QOS AND --time ARE ALWAYS SET IN THE SAME BREATH: a TimeLimit above the QOS ceiling parks
# the job on QOSMaxWallDurationPerJobLimit forever and reads as ordinary queueing.
set -uo pipefail

K=/grid/koo/home/christen/nov25_extra
W=$K/w300
Y=$K/w330/w330_yeast.sbatch
H=$W/w300_human_capacity.sbatch
POOLS=$K/pools_multicell
CTX=$K/bin
SB=/cm/shared/apps/slurm/current/bin/sbatch

[ -x "$SB" ] || { echo "w340: sbatch not found at $SB"; exit 1; }
[ -s "$Y" ]  || { echo "w340: yeast sbatch missing: $Y"; exit 1; }
[ -s "$H" ]  || { echo "w340: human sbatch missing: $H"; exit 1; }
[ -d "$W/repo" ] || { echo "w340: pinned snapshot missing at $W/repo"; exit 1; }
for d in 100000 300000 600000; do
  [ -s "$W/repo/outputs/yeast_corpus/pair_GluGly_d${d}.npz" ] || { echo "w340: yeast corpus d$d missing"; exit 1; }
done
[ -s "$W/repo/outputs/yeast_corpus/val_glugly20k.npz" ] || { echo "w340: yeast val missing"; exit 1; }
[ -s "$POOLS/motif_shared_core_d1000000.multicell.npz" ] || { echo "w340: human 1M pool missing"; exit 1; }
[ -s "$CTX/ar195_ctx_cp_motif_core_1000000.txt" ] || { echo "w340: human 1M context missing"; exit 1; }

LOG=$K/w340/launched_jobs.tsv
mkdir -p "$K/w340" || exit 1

sub() { # sub <label> <sbatch args...>
  local label="$1"; shift
  if [ "${DRYRUN:-0}" = "1" ]; then printf 'DRYRUN %s\n  %s\n' "$label" "$*"; return 0; fi
  local out; out=$("$SB" "$@" 2>&1); local rc=$?
  printf '%s\t%s\t%s\n' "$label" "$rc" "$out"
  printf '%s\t%s\t%s\t%s\n' "$(date -Is)" "$label" "$rc" "$out" >> "$LOG"
}

# ---------------------------------------------------------------- YEAST, V100, STARTABLE NOW
# D=600,000 is the largest clean nested rung on disk and the one w330 could only queue against
# h100. Cap 1500 min covers the measured p90 (1,031 V100-min) with 1.5x headroom; the 24M
# ceiling is twice what starved the two cancelled w330 cells.
sub w340_yd600k_v100 \
  --job-name=w340y --array=1-2 --account=cshlsbs --qos=slow_nice --time=3-00:00:00 \
  --gres=gpu:1 --constraint=v100 --exclude=bamgpu23 \
  --export=ALL,W_D=600000,W_CAP=1500,W_MAXPARAMS=24000000,W_BUDGET=50.0,W_ROUNDS=6,W_PERROUND=3,W_GPUCLASS=v100,W_TAG=w340_yd600k_v100 \
  "$Y"

# D=300,000: the rung w330 has on NEITHER class (it runs d100k on v100 and d600k on h100), so
# without it the size contrast has a hole exactly where the curve bends.
sub w340_yd300k_v100 \
  --job-name=w340y --array=1-3 --account=cshlsbs --qos=slow_nice --time=2-00:00:00 \
  --gres=gpu:1 --constraint=v100 --exclude=bamgpu23 \
  --export=ALL,W_D=300000,W_CAP=900,W_MAXPARAMS=20000000,W_BUDGET=30.0,W_ROUNDS=6,W_PERROUND=3,W_GPUCLASS=v100,W_TAG=w340_yd300k_v100 \
  "$Y"

# bio_ai has 3 free slots and a 2-day ceiling; same cell, different lane, so the two halves are
# independent draws at one rung rather than one draw with a longer wall.
sub w340_yd300k_bioai \
  --job-name=w340y --array=1-2 --account=koolab --qos=bio_ai --time=1-23:00:00 \
  --gres=gpu:1 --constraint=v100 --exclude=bamgpu23 \
  --export=ALL,W_D=300000,W_CAP=900,W_MAXPARAMS=20000000,W_BUDGET=30.0,W_ROUNDS=6,W_PERROUND=3,W_GPUCLASS=v100,W_TAG=w340_yd300k_bioai \
  "$Y"

# D=100,000 replication. Memory's standing result is that a single architecture-loop run has
# sigma ~0.008, the same size as the between-strategy gaps it is used to rank, so one run at a
# rung cannot carry the size comparison on its own.
sub w340_yd100k_v100 \
  --job-name=w340y --array=1-3 --account=cshlsbs --qos=slow_nice --time=1-12:00:00 \
  --gres=gpu:1 --constraint=v100 --exclude=bamgpu23 \
  --export=ALL,W_D=100000,W_CAP=500,W_MAXPARAMS=20000000,W_BUDGET=20.0,W_ROUNDS=8,W_PERROUND=3,W_GPUCLASS=v100,W_TAG=w340_yd100k_v100 \
  "$Y"

# default qos: 8 slots sitting empty, 12-hour ceiling. Sized to finish inside it (budget 11h
# against a 11:45 wall) so it is a complete small cell, not a cell killed by the wall.
sub w340_yd100k_def \
  --job-name=w340y --array=1-2 --account=cshlsbs --qos=default --time=11:45:00 \
  --gres=gpu:1 --constraint=v100 --exclude=bamgpu23 \
  --export=ALL,W_D=100000,W_CAP=450,W_MAXPARAMS=16000000,W_BUDGET=11.0,W_ROUNDS=6,W_PERROUND=3,W_GPUCLASS=v100,W_TAG=w340_yd100k_def \
  "$Y"

# ------------------------------------------------- HUMAN AT THE DEPLOYMENT SCALE, H100, QUEUED
# The user's stated human scale is D=1,000,000 and the live w320 runs 300,000. base_cap 270 is
# in H100-minutes-at-D=100k; time_budget scales it by (D/100k)^0.87, so the realised cap is
# 270 x 7.41 = 2,000 min/model. That is ~4.6x w320's realised 439 min at D=300k, which is the
# ratio needed to hold truncation no worse than w320's while D triples.
# STAMPED CAVEAT, carried in the group json by W_AXIS: hepg2_source is 0 for all 1,000,000
# rows of this pool, so its HepG2 column is oracle-derived, not measured.
sub w340_h1m_core_h100 \
  --job-name=w340h --array=1-1 --account=cshlsbs --qos=slow_nice --time=4-00:00:00 \
  --gres=gpu:1 --constraint=h100 --exclude=bamgpu23 \
  --export=ALL,W_D=1000000,W_POOL=$POOLS/motif_shared_core_d1000000.multicell.npz,W_CTX=$CTX/ar195_ctx_cp_motif_core_1000000.txt,W_CORPUS=motif_core,W_BASECAP=270,W_BUDGET=68.0,W_ROUNDS=4,W_PERROUND=3,W_GPUCLASS=h100,W_AXIS=deployment_scale_hepg2_oracle_derived \
  "$H"

echo "w340: submitted. log -> $LOG"
