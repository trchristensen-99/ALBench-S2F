#!/bin/bash
# Stage 1: select +100k from each reservoir's 300k candidate pool under one acquisition rule.
# The cap is passed explicitly: run_al's default of 200,000 silently selected from a fifth of
# the pool in an earlier arm family, and the assertion below is the only thing that would
# catch it coming back.
#SBATCH --job-name=rx190sel
#SBATCH --partition=gpuq
#SBATCH --account=cshlsbs
#SBATCH --qos=slow_nice
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --constraint=h100
#SBATCH --exclude=bamgpu23
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/rx190sel_%A_%a.log
set -euo pipefail
cd /grid/wsbs/home_norepl/christen/ALBench-S2F
MAN=/grid/koo/home/christen/nov25_extra/bin/rx190_select.tsv
BANK=/grid/koo/home/christen/nov25_extra/outputs/pm124/bank30k/bench38_ln_e500_wd2_30k_c20_pm124_seed30000
read -r TAG POOL SEEDSIZE RULE REP OUT < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$MAN")
echo "cell $TAG | pool $POOL | seed_size $SEEDSIZE | rule $RULE | rep $REP"
mkdir -p "$(dirname "$OUT")"
if [ -s "$OUT" ]; then echo "$TAG selection already present"; else
.venv/bin/python -u -m albench.acquisition.run_al \
  --pool "$POOL" --seed-size "$SEEDSIZE" --bank "$BANK" \
  --method "$RULE" --select 100000 --cap 300000 --seed "$REP" --out "$OUT"
fi
.venv/bin/python - "$OUT" <<'PY'
import json, sys
m = json.load(open(sys.argv[1].replace(".npz", "") + "_meta.json"))
assert m["candidates_scored"] >= 299700, f"only {m['candidates_scored']} candidates scored"
assert m["selected"] == 100000, m["selected"]
print(f"OK {m['method']}: {m['selected']:,} from {m['candidates_scored']:,} in {m['seconds']:.1f}s")
PY
echo DONE_RX190_SELECT
