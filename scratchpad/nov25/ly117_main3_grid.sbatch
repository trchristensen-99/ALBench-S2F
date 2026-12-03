#!/bin/bash
# ly117: follow up the main.3 result along the three axes it is not yet pinned on.
#
# main.3 -- the LAST convolutional block, before the head -- beat every other embedding site
# on all three endpoints (genomic 0.1636 vs head.2 0.1697 and main.2 0.1718). That came from
# ONE pool at ONE size with ONE composition, and the arms were all capped at 200,000 scored
# candidates, so three things are unknown and all three matter before the main run:
#
#   SIZE         the ladder says uncertainty saturates at ~6x the corpus; whether a geometry
#                rule does the same, or keeps improving, is a different question
#   COMPOSITION  main.3 may be good at separating the six reservoirs from each other rather
#                than at finding informative sequences, in which case a single-reservoir pool
#                would erase the advantage. The genomic-only arm is the test.
#   COMBINATION  uncertainty (0.1633) and farthest-point at main.3 (0.1636) are level, which
#                usually means they are finding different things. unc_then_diverse shortlists
#                by uncertainty and spreads inside the shortlist, in main.3's geometry.
#
# Everything shares the 30k genomic seed bank and selects 30k, so only the named axis moves.
#SBATCH --job-name=ly117
#SBATCH --partition=gpuq
#SBATCH --account=cshlsbs
#SBATCH --cpus-per-task=8
#SBATCH --mem=240G
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/ly117_%A_%a.log
set -euo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
cd "$REPO"
export PYTHONPATH="$PWD:$PWD/experiments"
export MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp HP_ALLOW_UNSTAMPED=1
mkdir -p "$KOO/logs" "$KOO/outputs/ly117" /tmp/$USER/mpl /tmp/$USER/tmp

BANK="$REPO/outputs/wed41/bench38_ln_e500_wd2_30k_c20"
SEED=30000; STEP=30000; N=60000
TRAIN="0=117000001,1=117000002,2=117000003"

# tag | pool | cap | method | layer | oversample
ARMS=(
  "size060k|u6_540000|60000|diversity_kmeans|main.3|0"
  "size200k|u6_540000|200000|diversity_kmeans|main.3|0"
  "size540k|u6_540000|539998|diversity_kmeans|main.3|0"
  "size1500k|u6_1500000|1499996|diversity_kmeans|main.3|0"
  "comp_genomic|genomic_only_540k|315000|diversity_kmeans|main.3|0"
  "comp_motifonly|motif_only_540k|539998|diversity_kmeans|main.3|0"
  "hyb_os2|u6_540000|539998|unc_then_diverse|main.3|2"
  "hyb_os4|u6_540000|539998|unc_then_diverse|main.3|4"
  "hyb_os8|u6_540000|539998|unc_then_diverse|main.3|8"
  "hyb_m1_os4|u6_540000|539998|unc_then_diverse|main.1|4"
  "base_epistemic|u6_540000|539998|epistemic|none|0"
)
IFS='|' read -r TAG POOLN CAP METHOD LAYER OS <<< "${ARMS[$SLURM_ARRAY_TASK_ID]}"
POOL="$KOO/pools/${POOLN}.npz"
[ -f "$POOL" ] || { echo "ly117: pool missing: $POOL (skipping this arm)"; exit 0; }

EXTRA=""
[ "$LAYER" != "none" ] && EXTRA="--embed-layer $LAYER"
[ "$OS" != "0" ] && EXTRA="$EXTRA --oversample $OS"
echo "ly117 $TAG: pool=$POOLN cap=$CAP method=$METHOD layer=$LAYER oversample=$OS"

NEXT="$KOO/pools/sel_ly117_${TAG}_d${N}.npz"
if [ ! -f "$NEXT" ]; then
  .venv/bin/python -m albench.acquisition.run_al \
    --pool "$POOL" --seed-size "$SEED" --cap "$CAP" \
    --bank "$BANK" --method "$METHOD" $EXTRA --select "$STEP" --seed 0 --out "$NEXT"
fi
# The cap is the variable in four of these arms, so confirm what was scored rather than
# trusting the flag -- an arm that silently fell back to run_al's 200,000 default would be
# three rungs of this ladder reporting the same experiment.
.venv/bin/python - "$NEXT" "$CAP" <<'PY'
import json, sys
m = json.load(open(sys.argv[1].replace(".npz", "_meta.json")))
got, want = m.get("candidates_scored"), int(sys.argv[2])
if got is not None and got < want * 0.999:
    raise SystemExit(f"ly117: scored {got:,} of {want:,} -- this arm is mislabelled")
print(f"verified {got:,} candidates scored | layer={m.get('embed_layer')} oversample={m.get('oversample')}")
PY

.venv/bin/python scripts/program_oct22/bench33_legnet.py \
  --D "$N" --cfg e500_wd2 --seeds "$TRAIN" \
  --ctx 20 --save-weights --pool "$NEXT" --out-root "$KOO/outputs/ly117/${TAG}"
echo "ly117 $TAG done"
