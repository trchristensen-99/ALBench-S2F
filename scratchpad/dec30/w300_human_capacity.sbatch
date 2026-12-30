#!/bin/bash
# w320 (AXES: TIME BUDGET and CORPUS) -- the human architecture search with a cap big enough
# that high-capacity models actually finish, and the same search run on three different
# training corpora.
#
# ===========================================================================================
# AXIS 1: TIME BUDGET. THE >=10M PARAMETER BAND IS UNMEASURED, NOT BAD.
#
# From $K/outputs/hb215_dec30.json (517 candidates at D=300k), best_by_param_band:
#
#     params      n     frac_truncated   best_test_oracle_r
#     1M-3M      70         0.057              0.9562
#     3M-10M    241         0.469              0.9598
#     10M-30M   156         0.833              0.9572     <-- 83% never finished
#     30M-100M   11         1.000              0.9506     <-- 100% never finished
#
# and capacity: corr(params, truncated) = +0.549, corr(params, val | converged) = -0.096.
# The big models are not losing on merit; five of six never reach their own stopping rule. The
# one endpoint that rewards capacity is OOD -- the hb215 ladder runs 0.7090 (1x LegNet) ->
# 0.7328 (2x) -> 0.7359 (incumbent) -> 0.7474 once hrnet_10m joins -- and NOTHING in the loop
# selects for it. So the cheapest honest test is not a new method: it is the same search with
# enough clock, and then reading the same band table.
#
# WHY --base_cap_min AND NOT --model_max_min. They are different levers:
#     --model_max_min X  -> cap = X, flat, NOT GPU-scaled      (arch_autoresearch.py:1316-1320)
#     --base_cap_min  X  -> cap = max(X * GPU_FACTOR, measured need)   (time_budget.py:133-136)
# Only the second can never censor: it is raised to the measured requirement if it is below it.
#
# WHY NOT SIMPLY OMIT BOTH. Omitting them gives recommended_cap_min(300000,'H100') = 117 min,
# and that is demonstrably still too small. A real ar195 meta,
# $K/outputs/ar195/cp_genomic_w2x4_n2_d300000/r03_arch_07_meta.json, shows a 12.5M-parameter
# model that was ALREADY given the D-scaled budget -- time_cap_s 35109.87 s, which is exactly
# recommended_cap_min(300000,'V100') -- and still stopped at 57 of 100 epochs with
# stop_reason=time_cap. time_budget.py's own docstring agrees: the repaired cap audit puts the
# p90 V100 need at D=300k at 831 min against the 587 the module recommends, i.e. the module
# under-recommends by ~1.42x at this size.
#
#     117 min x 1.42 = 166   ->   --base_cap_min 170 (H100)
#
# That is the whole intervention. Everything else is held at ar195's values so the new models
# drop into the SAME best_by_param_band table and the band-vs-band comparison is a comparison
# of clock, not of configuration.
#
# ===========================================================================================
# AXIS 2: CORPUS. Memory's standing result is that picking the reservoir is worth ~4x picking
# the acquisition rule (OOD swing +0.176 vs +0.048). What has never been asked is whether the
# best ARCHITECTURE depends on the corpus it is searched on -- i.e. whether an architecture
# recommendation is corpus-transferable or has to be made per corpus. The multicell pools and
# their matched ar195 cross-D context files exist for genomic, random and mutagenesis at
# D=300k, so this costs one flag per cell and no new data.
#
# genomic is the capacity arm above, so the corpus contrast is genomic (bio_ai) vs random and
# mutagenesis (slow_nice), ALL AT THE SAME CAP. The corpus cells are not a second cap
# experiment: they differ from the genomic cells in --reservoir_cache and --context_file only.
#
# ===========================================================================================
# WHAT IS COPIED FROM ar195 VERBATIM, AND WHY COPYING MATTERS MORE THAN CHOOSING.
# --n_out 2, --flank_ctx 20, --shift_max 10, --max_params 40000000, --guidance none,
# --style reflect, --elites 2, --local_share 0.25:0.60, and the per-corpus --context_file.
# Proposer-side arms are measured null on both organisms, so varying them here would buy
# another null AND break the band-table comparison. The band table is built from ar195's
# n_out=2 models; a cell that changed the proposer config would not be readable against it.
#
# THREE THINGS THIS SCRIPT MUST NOT DO, each of which is a real failure mode:
#   * DO NOT export AL_SHIFT_MAX. arch_autoresearch.py:1595-1602 raises SystemExit if it is
#     preset and differs from the task standard. The yeast script exports 0 because yeast has
#     no flank to slide over; on the human path the trainer resolves and stamps it itself
#     (wide=True -> 0, because WideCrop already shifts over REAL plasmid bases). The yeast
#     value happens to match, but relying on that is luck, not design.
#   * DO NOT export AL_ARCH_CONTEXT. ar195 never set it; its tiers are the human standard and
#     the default (none) is what every comparable model was produced with.
#   * DO NOT pass --seq_len or --fixed_length. seq_len is OVERWRITTEN to 200 + 2*ctx_F = 240
#     (line 1576) and fixed_length is set automatically from wide (line 1572). Passing them
#     changes nothing on a good day and silently disagrees with the standard on a bad one.
#
# HP_ALLOW_UNSTAMPED=1 is REQUIRED: the multicell pools carry no provenance stamp and
# experiments/scaling_hp_search.py:297,384 refuse them without it.
#SBATCH --job-name=w320
#SBATCH --partition=gpuq
#SBATCH --cpus-per-task=8
#SBATCH --mem=90G
#SBATCH --exclude=bamgpu23
#SBATCH --requeue
#SBATCH --signal=B:USR1@300
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/%x_%A_%a.log
set -uo pipefail

K=/grid/koo/home/christen/nov25_extra
LIVE=/grid/wsbs/home_norepl/christen/ALBench-S2F
SNAP=$K/w300/repo
PY=$LIVE/.venv/bin/python

W_D=${W_D:?set W_D}
W_POOL=${W_POOL:?set W_POOL}            # absolute path to the .multicell.npz
W_CTX=${W_CTX:?set W_CTX}               # absolute path to the matched ar195 context file
W_CORPUS=${W_CORPUS:?set W_CORPUS}      # short name, goes in the cell name and the stamp
W_BASECAP=${W_BASECAP:?set W_BASECAP}   # H100-equivalent minutes, GPU-scaled by time_budget
W_BUDGET=${W_BUDGET:?set W_BUDGET}
W_ROUNDS=${W_ROUNDS:?set W_ROUNDS}
W_PERROUND=${W_PERROUND:?set W_PERROUND}
W_GPUCLASS=${W_GPUCLASS:?set W_GPUCLASS}
W_AXIS=${W_AXIS:?set W_AXIS}            # time_budget | corpus -- recorded, for the readout
OUT=$K/outputs/w320
JOB=${SLURM_ARRAY_TASK_ID:?this script is an array job}
CELL="w320_${W_CORPUS}_d${W_D}_r${JOB}"

mkdir -p "$OUT/$CELL" "$K/logs" || exit 1

# THE HUMAN WAVE RUNS FROM THE LIVE REPO, NOT FROM THE w300 SNAPSHOT. This is the opposite of
# the yeast wave and the reason is mechanical, not stylistic.
#
# albench/core/paths.py:_find_repo_root() anchors REPO_ROOT by walking up from
# Path(__file__) -- the albench package's OWN location -- until it finds pyproject.toml. It
# reads neither the cwd nor ALBENCH_REPO. So PYTHONPATH=$SNAP forces REPO_ROOT=$SNAP, and
# every repo-relative asset (paths.py:648 `p = REPO_ROOT / rel`) then resolves under a
# snapshot that deliberately excludes outputs/ and 113 GB of data/. The yeast wave is immune
# because its corpora and data/yeast ARE inside the snapshot; the human path is not, and
# load_chr_train_pool's holdout assets would resolve to files that do not exist.
#
# Pinning buys nothing here anyway. The snapshot exists so a run can stamp `D` and
# `shift_max_used`; the LIVE working tree already carries both (they are uncommitted edits to
# arch_autoresearch.py), and it is the exact code that produced the 765 existing ar195 metas
# this wave's band table is read against. Running anything else would make the comparison a
# code comparison.
#
# The tree is uncommitted, so provenance is recorded rather than assumed: the group stamp below
# captures `git rev-parse HEAD` AND an md5 of `git diff`, so a later reader can prove whether
# the tree moved under a multi-day wave.
cd "$LIVE" || exit 1
export PYTHONPATH="$LIVE:$LIVE/experiments"
export ALBENCH_REPO="$LIVE"
export ALBENCH_EVAL_MULTICELL="$K/eval_multicell"
export MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp HP_ALLOW_UNSTAMPED=1
mkdir -p /tmp/$USER/mpl /tmp/$USER/tmp
export PATH="/grid/wsbs/home_norepl/christen/.local/bin:$PATH"
export CLAUDE_BIN=/grid/wsbs/home_norepl/christen/.local/bin/claude
export LLM_MODEL=claude-opus-4-5
export AL_RC_MODE=aug
export AL_ONECYCLE_FULL=1
# AL_SHIFT_MAX and AL_ARCH_CONTEXT are deliberately NOT exported -- see the header.

command -v claude >/dev/null || { echo "w320: claude CLI not on PATH -- a missing proposer exits 0 and reads as a finished run"; exit 1; }
[ -x "$PY" ] || { echo "w320: venv python missing at $PY"; exit 1; }
[ -s "$W_POOL" ] || { echo "w320: pool missing: $W_POOL"; exit 1; }
[ -s "$W_CTX" ]  || { echo "w320: context file missing: $W_CTX"; exit 1; }
[ -d "$ALBENCH_EVAL_MULTICELL" ] || { echo "w320: eval panel missing: $ALBENCH_EVAL_MULTICELL"; exit 1; }
# The 18-set multicell panel is what makes test_pred_ood (and therefore the OOD readout that
# justifies this wave) possible. An incomplete panel would still train happily and simply not
# write the endpoint the wave exists to measure.
NPANEL=$(ls "$ALBENCH_EVAL_MULTICELL"/*.multicell.npz 2>/dev/null | wc -l)
[ "$NPANEL" -eq 18 ] || { echo "w320: eval panel has $NPANEL sets, expected 18"; exit 1; }
[ -s "$ALBENCH_EVAL_MULTICELL/ood_oracle.multicell.npz" ] || { echo "w320: ood eval set missing"; exit 1; }

GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
echo "GPU: $GPU_NAME"
case "$(echo "$GPU_NAME" | tr '[:upper:]' '[:lower:]')" in
  *"$W_GPUCLASS"*) : ;;
  *) echo "w320: FAILED -- base cap ${W_BASECAP}min is sized for $W_GPUCLASS but this node has '$GPU_NAME'"; exit 1 ;;
esac

# Read the human input standard FROM THE MODULE, never retyped. AGENTS.md: do not hard-code
# 200; the constants live in harness_standard.py and a wave that retypes them is one copy away
# from being quietly non-standard. ar195 used this exact idiom.
read -r STD_F STD_S < <("$PY" -c \
  'from albench.arch_search.harness_standard import FLANK_CTX, SHIFT_MAX; print(FLANK_CTX, SHIFT_MAX)')
[ "$STD_F" = "20" ] && [ "$STD_S" = "10" ] || { echo "w320: harness standard is F=$STD_F S=$STD_S, expected 20/10"; exit 1; }
echo "human standard: flank_ctx=$STD_F shift_max=$STD_S -> input 240 bp"

LIVE_SHA=$(git -C "$LIVE" rev-parse HEAD)
LIVE_DIRTY=$(git -C "$LIVE" diff | md5sum | cut -d" " -f1)
echo "live repo sha: $LIVE_SHA  working-tree diff md5: $LIVE_DIRTY"
echo "cell=$CELL corpus=$W_CORPUS D=$W_D base_cap=${W_BASECAP}min budget=${W_BUDGET}h class=$W_GPUCLASS axis=$W_AXIS"
"$PY" -c "import albench; assert albench.__file__.startswith('$LIVE'), albench.__file__; print('albench:', albench.__file__)" || exit 1
# Print the cap the module will actually choose, BEFORE training, so the log carries the number
# rather than leaving it to be inferred from a meta six hours later.
"$PY" -c "
from albench.core.time_budget import per_model_cap_min, recommended_cap_min, gpu_class
g='$GPU_NAME'; D=$W_D
print(f'  class={gpu_class(g)}  measured need={recommended_cap_min(D,g):.1f} min  '
      f'asked base={$W_BASECAP} -> cap={per_model_cap_min(D,g,$W_BASECAP):.1f} min')"

cat > "$OUT/$CELL/w300_group.json" <<JSON
{
  "wave": "w320",
  "axis": "$W_AXIS",
  "question": "time_budget: does the >=10M parameter band win on OOD once models are given enough clock to finish? corpus: does the best architecture depend on the corpus it was searched on?",
  "cell": "$CELL",
  "corpus": "$W_CORPUS",
  "pool": "$W_POOL",
  "context_file": "$W_CTX",
  "D": $W_D,
  "gpu_class_pinned": "$W_GPUCLASS",
  "gpu_name": "$GPU_NAME",
  "base_cap_min": $W_BASECAP,
  "budget_hours": $W_BUDGET,
  "rounds": $W_ROUNDS,
  "per_round": $W_PERROUND,
  "cap_basis": "recommended_cap_min(300000,'H100') = 117 min is still censoring: a real ar195 12.5M model given exactly the D-scaled V100 budget (time_cap_s 35109.87 = recommended_cap_min(300000,'V100')) still stopped at 57/100 epochs with stop_reason=time_cap. time_budget.py's own docstring puts the p90 need at 831 min against the 587 recommended, i.e. ~1.42x under. 117 x 1.42 = 166 -> 170.",
  "lever": "--base_cap_min (raised to the measured need if below it), NOT --model_max_min (flat, not GPU-scaled, and able to censor)",
  "held_from_ar195": "n_out=2, flank_ctx=20, shift_max=10, max_params=40000000, guidance=none, style=reflect, elites=2, local_share=0.25:0.60, per-corpus context_file -- so new models land in the SAME best_by_param_band table and the contrast is clock, not configuration",
  "ood_is_post_hoc": "the loop records no OOD scalar; selection is val_pearson only. OOD is computed by the readout from <cell>/<model_id>.npz:test_pred_ood against <cell>/labels.npz:oracle_ood, as scripts/analysis/hb215_human_landscape_dec30.py does.",
  "baseline_table": "$K/outputs/hb215_dec30.json best_by_param_band at D=300000 (517 candidates): 10M-30M n=156 frac_truncated 0.833 best 0.9572; 30M-100M n=11 frac_truncated 1.000 best 0.9506",
  "code_tree": "$LIVE",
  "git_sha": "$LIVE_SHA",
  "working_tree_diff_md5": "$LIVE_DIRTY",
  "why_live_not_snapshot": "paths.py anchors REPO_ROOT on albench.__file__, so running human code from the snapshot would resolve repo-relative assets under a tree that excludes outputs/ and 113GB of data/. The live tree already carries the D and shift_max_used stamps and produced the 765 ar195 metas this wave is compared against.",
  "slurm_job": "${SLURM_ARRAY_JOB_ID:-na}_${SLURM_ARRAY_TASK_ID:-na}",
  "qos": "${SLURM_JOB_QOS:-na}",
  "node": "$(hostname)",
  "stamped_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
}
JSON

sleep $(( (JOB - 1) * 75 ))

trap 'echo "[trap] USR1: asking the trainer to checkpoint and requeue"; kill -USR1 "$CHILD" 2>/dev/null' USR1

"$PY" -u -m albench.arch_search.arch_autoresearch \
  --task k562 \
  --reservoir_cache "$W_POOL" \
  --n_out 2 \
  --D "$W_D" \
  --out_dir "$OUT/$CELL" \
  --rounds "$W_ROUNDS" --per_round "$W_PERROUND" \
  --max_params 40000000 \
  --base_cap_min "$W_BASECAP" \
  --budget_hours "$W_BUDGET" \
  --flank_ctx "$STD_F" --shift_max "$STD_S" \
  --guidance none --style reflect \
  --elites 2 --local_share 0.25:0.60 \
  --context_file "$W_CTX" \
  --requeue --resume < /dev/null &
CHILD=$!
RC=0
while kill -0 "$CHILD" 2>/dev/null; do wait "$CHILD"; RC=$?; done

echo "### cell=$CELL rc=$RC"
echo "$CELL	$W_CORPUS	$W_D	$W_GPUCLASS	$RC	$(date -Is)" >> "$OUT/cell_exit_codes.tsv"
exit $RC
