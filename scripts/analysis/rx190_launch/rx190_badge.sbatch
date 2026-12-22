#!/bin/bash
# BADGE and its two controls, on the CPU queue and on purpose.
#
# albench.acquisition.badge.kmeanspp is exact single-threaded numpy, O(k*n*d). Measured on
# the existing arms at k=30,000 it takes 6,878 s against 300k candidates while the epistemic
# rule takes 19 s on the same pool, and the cost is linear in k, so this project's k=100,000
# batch is a multi-hour job however it is scheduled. A GPU would not change that: the k-means
# loop is the cost, not the forward pass. Running it here keeps the 300-epoch students on the
# GPUs and makes the timing number an honest one for the cost curve the final 100M+ reservoir
# has to be planned against.
#
# badge_epistemic_only and badge_kmeanspp_only are each half of the fusion. Without them a
# gain cannot be attributed, and BADGE's known failure mode -- a plausible full batch that is
# really k-means++ on identical zero vectors -- looks exactly like a result.
#SBATCH --job-name=rx190bdg
#SBATCH --partition=cpuq
#SBATCH --account=cshlsbs
#SBATCH --qos=cpuq_base
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=2-00:00:00
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/rx190bdg_%A_%a.log
set -euo pipefail
cd /grid/wsbs/home_norepl/christen/ALBench-S2F
MAN=/grid/koo/home/christen/nov25_extra/bin/rx190_badge.tsv
BANK=/grid/koo/home/christen/nov25_extra/outputs/pm124/bank30k/bench38_ln_e500_wd2_30k_c20_pm124_seed30000
read -r TAG POOL RULE REP OUT < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$MAN")
echo "cell $TAG | rule $RULE | rep $REP"
if [ -s "$OUT" ]; then echo "$TAG already selected"; exit 0; fi
.venv/bin/python -u -m albench.acquisition.run_al \
  --pool "$POOL" --seed-size 300000 --bank "$BANK" \
  --method "$RULE" --select 100000 --cap 300000 --seed "$REP" --out "$OUT"
echo DONE_RX190_BADGE
