#!/bin/bash
# pa118: does telling the proposer more actually produce better architectures?
#
# The search prompt was written to be deliberately unguided -- "the point is to find out what
# it reaches for unprompted" -- and that is a good baseline but it is not what a production
# run wants. The open question is how much guidance helps before it starts narrowing the
# search to a restatement of what we already believe.
#
# Five tiers, each a strict superset of the one before:
#   none         the original prompt, unchanged (the baseline that must stay reproducible)
#   essentials   + the facts whose absence causes an AVOIDABLE failure rather than an
#                interesting one: the input is already framed at 240bp with real flanks, the
#                shift and reverse-complement augmentation happen outside the model, the
#                schedule is ~800 epochs at 10k, and scoring is on three distributions
#   deliverable  + why this search exists and that mechanism diversity is the point
#   reference    + a description of the LegNet incumbent it has to beat
#   full         + folklore: Muon, and the things that did not work for us
#
# The split is deliberate. `essentials` is information a proposer cannot reasonably infer and
# would waste a proposal on; everything above it is opinion, and opinion can narrow a search
# as easily as it can focus one. Three replicates per tier because a single run of a
# stochastic proposer says nothing -- the quantity of interest is the spread, not one draw.
#
# D = 10,000 so a tier costs hours rather than days. Whatever wins here gets re-run at 30k
# and 100k before it is adopted; a prompt that helps only in the small-data regime is a
# finding about the regime, not about the prompt.
#SBATCH --job-name=pa118
#SBATCH --partition=gpuq
#SBATCH --account=cshlsbs
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/pa118_%A_%a.log
set -euo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
cd "$REPO"
export PYTHONPATH="$PWD:$PWD/experiments"
export MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp HP_ALLOW_UNSTAMPED=1
mkdir -p "$KOO/logs" "$KOO/outputs/pa118" /tmp/$USER/mpl /tmp/$USER/tmp

TIERS=(none essentials deliverable reference full)
i=$SLURM_ARRAY_TASK_ID
TIER=${TIERS[$(( i % 5 ))]}
REP=$(( i / 5 + 1 ))
OUT="$KOO/outputs/pa118/${TIER}_rep${REP}"

export AL_ARCH_CONTEXT="$TIER"
# Every tier trains under the same recipe and the same budget, so the only thing that differs
# is what the proposer was told. A tier that also got more epochs would be untestable.
export AL_RECIPE_MODE=tuned AL_ONECYCLE_FULL=1
echo "pa118: tier=$TIER rep=$REP D=10000 -> $OUT"

.venv/bin/python -m albench.arch_search.arch_autoresearch \
  --rounds 3 --per_round 8 --D 10000 --seq_len 240 \
  --budget_hours 6 --style reflect \
  --out "$OUT" 2>&1 | tail -40

# Verify the prompt that was actually sent, rather than the one we meant to send: the tier is
# passed by environment variable, and an unset variable would silently run `none` five times.
.venv/bin/python - "$OUT" "$TIER" <<'PY'
import sys
from pathlib import Path
out, tier = Path(sys.argv[1]), sys.argv[2]
ps = sorted((out / "prompts").glob("prompt_r*.txt"))
if not ps:
    raise SystemExit("pa118: no prompt was written; cannot confirm which tier ran")
t = ps[0].read_text()
marks = {
    "essentials": "240 total",
    "deliverable": "WHY THIS SEARCH EXISTS",
    "reference": "THE INCUMBENT",
    "full": "Muon",
}
want = {"none": [], "essentials": ["essentials"], "deliverable": ["essentials", "deliverable"],
        "reference": ["essentials", "deliverable", "reference"],
        "full": ["essentials", "deliverable", "reference", "full"]}[tier]
for k, m in marks.items():
    present = m in t
    if (k in want) != present:
        raise SystemExit(f"pa118: tier {tier} -- block {k!r} present={present}, expected {k in want}")
print(f"pa118: verified prompt for tier {tier} ({len(t):,} chars, blocks {want or ['none']})")
PY
echo "pa118 ${TIER}_rep${REP} done"
