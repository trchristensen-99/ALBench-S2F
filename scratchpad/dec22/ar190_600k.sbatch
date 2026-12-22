#!/bin/bash
# ar190: architecture search AT THE DEPLOYMENT SIZE (D=600,000), which no cell has ever run.
#
# WHY A NEW SIZE. Architecture rank does not transfer across scale: over CAMEO's single
# doubling (268k -> 669k) the Spearman correlation of architecture rank is 0.50. Every
# architecture this project has is therefore selected at 10k-300k and is an extrapolation at
# the 600k-4M sizes the library will actually be built at. Search at the target.
#
# WHY A NEW LAUNCHER rather than another ar129 index. ar129 derives its reservoir path from
# ${SEARCH_CORPUS}_d${D}.npz under grid_pools/k562_nested and refuses to start when that file
# is absent -- it checks the DERIVED path even when AR_POOL overrides it, so no ar129 index
# can run on a pool that lives anywhere else. The 600k corpus is the chr-train ref+alt cache,
# not a reservoir pool, so the check can never pass. ar129 also clobbers AR_ROUNDS/AR_PER for
# any index >= 8 from a `case` on the array index, which is how a sweep over loop shape
# silently ran identical cells.
#
# WHAT VARIES. The deliverable is a pool of architectures that are MUTUALLY DIFFERENT, not a
# single winner, so the cells differ in the things that decide what gets proposed:
#   * loop shape (rounds x proposals-per-round) at a FIXED model count of 16. Four-wide
#     rounds structurally prevent refinement -- all four proposals share one context and
#     cannot see each other -- so 2-wide x many rounds is the refinement arm and 8-wide x 2
#     is the breadth arm. Holding the model count fixed matters: best-of-N rises with N, so a
#     wall-clock-matched comparison would quietly be a comparison of N.
#   * refinement pressure (--elites, --local_share). Across 1,611 models this loop proposed
#     1,594 distinct ideas because --elites defaulted to 0 and the proposer never saw source
#     code; CAMEO's winners sit 3-4 edits deep with 171/198 models naming a parent.
#   * what the proposer knows: the 341-architecture CAMEO digest vs no prior at all, the
#     guidance block, the persona, and whether it is told the deploy metric is an ensemble.
#
# EPOCHS ARE THE PROPOSER'S, deliberately. The tuned-LegNet horizon is per size and falls as
# the corpus grows (800 at 10k, 300 at 300k); CAMEO at 669k reports best_epoch 66-115, median
# 90. Pinning a small-D horizon here would overtrain. Early stopping keeps it honest.
#
# THE CAP IS SIZED FROM TWO MEASUREMENTS AT OR NEAR THIS SIZE, not scaled from a small one.
# mc180 trained LegNet on these exact 639,279 rows for 300 epochs in 188.7 min on a V100
# (~0.63 min/epoch), but ar129's ctx1_ep0_rep1_d300000 took 104 min on an H100 for a
# 1.07M-parameter proposal at batch 128 and 90 epochs -- 1.2 min/epoch at HALF the rows and a
# fifth of the parameters. Batch size, not capacity, is what costs here, and the proposer
# picks it. 420 min is the cap that lets the second of those run to its last epoch at 600k.
#
# THE PROPOSER IS NEVER TOLD HOW MANY ROWS IT IS TRAINING ON. Nothing in TRAIN_NOTE,
# size_push or the guidance blocks states the training-set size, so round 0 at 600k would be
# proposed by a model whose only calibration is runs at 10k-300k -- which is how a 300-epoch,
# batch-128 proposal gets written and then guillotined. The size note goes in the CONTEXT
# file, not the baseline file, because _round_note drops the baseline file entirely when
# --guidance is none, and one of these cells is deliberately a guidance=none cell.
#SBATCH --job-name=ar190
#SBATCH --partition=gpuq
#SBATCH --account=cshlsbs
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
# 96G, not ar129's 32G: the one-hot of 600,000 x 4 x 260 is 2.5 GB on its own and is built
# alongside the 18 evaluation sets and a copy of the string pool.
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/ar190_%A_%a.log
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --signal=B:USR1@300
set -euo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
cd "$REPO"
export PYTHONPATH="$PWD:$PWD/experiments" ALBENCH_REPO="$REPO"
export ALBENCH_EVAL_MULTICELL="$KOO/eval_multicell"
export MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp
# No HP_ALLOW_UNSTAMPED. The obvious pool here is the raw corpus cache
# outputs/chr_split_cache/chr_train_all_alleles.npz, which carries no oracle_id, so the stamp
# guard has to be switched off to use it -- and the guard is right. Joining on sequence: the
# oracle_v3 K562 ensemble reproduces the stamped grid_pools/k562_nested/genomic_d300000.npz
# EXACTLY (r = 1.000000, mean|diff| = 0.0000 over their 76,574 shared rows), while that same
# stamped pool disagrees with the raw corpus's stored column at r = 0.9645, mean|diff| =
# 0.2035 over all 300,000 shared rows. The corpus file predates the oracle_v3 checkpoints by
# four months. Training here on its column would put every 600k cell on a target no other cell
# in the project uses, with nothing in the output to say so. ar190_merge_pool.py writes a
# re-scored, stamped pool instead and that is what these cells read.
export LLM_MODEL="${LLM_MODEL:-claude-opus-4-5}"
export PATH="/grid/wsbs/home_norepl/christen/.local/bin:$PATH"
if [ "${AR_ACCOUNT:-lab}" = "cshl" ]; then
  export CLAUDE_BIN=/grid/koo/home/christen/bin_claude_cshl
  export CLAUDE_CONFIG_DIR=/grid/koo/home/christen/.claude_cshl
  export PATH="/grid/koo/home/christen:$PATH"
else
  export CLAUDE_BIN=/grid/wsbs/home_norepl/christen/.local/bin/claude
fi
command -v claude >/dev/null || { echo "ar190: claude CLI not on PATH"; exit 1; }
mkdir -p "$KOO/logs" "$KOO/outputs/ar190" /tmp/$USER/mpl /tmp/$USER/tmp
# The RC protocol, measured at 0.032 genomic r on the LegNet at 30k. consistency is the unset
# default, so leaving it unset is a choice and not a neutral one.
export AL_RC_MODE="${AR_RC:-aug}"
# A one-cycle schedule only anneals at its end; without this the default patience of 8 breaks
# out mid-schedule and the model is scored before its learning rate came down.
export AL_ONECYCLE_FULL=1

D="${AR_D:-600000}"
i=$SLURM_ARRAY_TASK_ID
# Two context files, differing only in whether the 341-architecture CAMEO digest follows the
# size note. "No prior" means no prior ARCHITECTURES; withholding the size of the training
# set as well would not be a cleaner control, it would just be a worse-briefed cell.
CTX_FULL="$KOO/bin/ar190_ctx_600k.txt"
CTX_SIZE="$KOO/bin/ar190_ctx_600k_sizeonly.txt"
# EVERY CELL IS 10 PROPOSALS, and that is the only thing bounding its compute.
# --budget_hours does NOT bound a cell: the loop sets t_start = time.time() when the process
# starts and compares the budget against that, so a preempted cell that requeues is handed a
# fresh budget, and on a preemptible queue it is never reached. (The same is true of every
# ar129 cell that was ever preempted, whatever --budget_hours it was given.) 10 proposals at
# the measured ~2-3.5 h per model at this size is ~25-35 GPU-h per cell, ~150 for the wave.
#
# Holding the count equal across cells is also what makes them comparable: best-of-N rises
# with N, so a cell with more draws would look better for that reason alone.
#
# Cells 0, 1, 3 and 4 share the 5x2 shape so that the refinement, prior and prompt contrasts
# are not confounded with it; cell 2 is the shape contrast against cell 0.
EXTRA=()
case "$i" in
  # shape 5x2, elites 2 -- the refinement baseline, and the archive's default prompt
  0)  TAG=deep_el2;    ROUNDS=5; PER=2; ELITES=2; LOCAL=0.25:0.60; STYLE=reflect;         GUID=none;       CTXF="$CTX_FULL" ;;
  # harder refinement: twice the elites, and a local share that anneals 40% -> 80% instead
  # of 25% -> 60%, so most of the budget is spent editing rather than inventing
  1)  TAG=deep_el4;    ROUNDS=5; PER=2; ELITES=4; LOCAL=0.40:0.80; STYLE=explore_reflect; GUID=known_good; CTXF="$CTX_FULL" ;;
  # breadth: 5 proposals per round cannot see each other, so this cell structurally cannot
  # refine, and gets one feedback step instead of four
  2)  TAG=broad_el0;   ROUNDS=2; PER=5; ELITES=0; LOCAL=0.25:0.60; STYLE=explore;         GUID=open;       CTXF="$CTX_FULL" ;;
  # the same loop with no architecture prior: the size note, not the 341-model digest
  3)  TAG=noprior;     ROUNDS=5; PER=2; ELITES=2; LOCAL=0.25:0.60; STYLE=reflect;         GUID=minimal;    CTXF="$CTX_SIZE" ;;
  # told the deploy metric is an ENSEMBLE, and given two rounds of exploit before explore --
  # the only cell with a reason to propose something that complements what it already has
  4)  TAG=ensaware;    ROUNDS=5; PER=2; ELITES=2; LOCAL=0.25:0.60; STYLE=reflect;         GUID=known_good; CTXF="$CTX_FULL"
      EXTRA+=(--ensemble_aware --phase_split 2) ;;
  # 10+: two of the same shapes against a multi-condition pool (K562 + HepG2), which needs
  # AR_POOL and AR_NOUT to agree with the pool's label columns.
  10) TAG=mc_deep_el2; ROUNDS=3; PER=2; ELITES=2; LOCAL=0.25:0.60; STYLE=reflect;         GUID=none;       CTXF="$CTX_FULL" ;;
  11) TAG=mc_broad;    ROUNDS=2; PER=3; ELITES=0; LOCAL=0.25:0.60; STYLE=explore;         GUID=open;       CTXF="$CTX_FULL" ;;
  *)  echo "ar190: no cell $i"; exit 1 ;;
esac
# Env overrides, applied AFTER the table so they cannot be silently clobbered by it -- the
# ar129 failure mode. Every one of them lands in the tag, so an overridden cell cannot share
# a directory with the cell it was derived from.
[ -n "${AR_ROUNDS:-}" ] && { ROUNDS="$AR_ROUNDS"; TAG="${TAG}_r${ROUNDS}"; }
[ -n "${AR_PER:-}" ]    && { PER="$AR_PER";       TAG="${TAG}_p${PER}"; }
[ -n "${AR_ELITES:-}" ] && { ELITES="$AR_ELITES"; TAG="${TAG}_el${ELITES}"; }
[ -n "${AR_GUIDANCE:-}" ] && { GUID="$AR_GUIDANCE"; TAG="${TAG}_g${GUID}"; }

NOUT="${AR_NOUT:-1}"
POOL="${AR_POOL:-$KOO/pools_multicell/ar190_600k/chr_train_all_alleles.v3.npz}"
[ -f "$POOL" ] || { echo "ar190: no pool at $POOL"; exit 1; }
[ "$NOUT" != "1" ] && TAG="${TAG}_n${NOUT}"
TAG="${TAG}_d${D}"
[ -n "${AR_SUFFIX:-}" ] && TAG="${TAG}_${AR_SUFFIX}"
OUT="$KOO/outputs/ar190/$TAG"
mkdir -p "$OUT"

AUTH=/tmp/$USER/tmp/ar190_auth_$i.txt
echo "Reply with the word OK." | timeout 180 "$CLAUDE_BIN" -p --model "$LLM_MODEL" >"$AUTH" 2>&1 \
  || { echo "ar190: the CLI did not answer -- $(tail -2 "$AUTH" 2>/dev/null)"; exit 1; }
echo "ar190: proposer reachable ($(tr -d '\n' <"$AUTH" | cut -c1-40))"

ARGS=(--rounds "$ROUNDS" --per_round "$PER" --D "$D" --resume
      --style "$STYLE" --guidance "$GUID"
      --budget_hours "${AR_BUDGET_HOURS:-24}"
      --model_max_min "${AR_MODEL_MAX_MIN:-420}"
      --max_params "${AR_MAX_PARAMS:-40000000}"
      --reservoir_cache "$POOL" --n_out "$NOUT"
      --flank_ctx 20 --shift_max 10
      --out_dir "$OUT")
[ -n "$CTXF" ] && ARGS+=(--context_file "$CTXF")
[ "$ELITES" != "0" ] && ARGS+=(--elites "$ELITES" --local_share "$LOCAL")

echo "ar190 $TAG: model=$LLM_MODEL rounds=${ROUNDS}x${PER} elites=$ELITES local=$LOCAL style=$STYLE guidance=$GUID n_out=$NOUT D=$D rc=$AL_RC_MODE"
echo "ar190 pool=$POOL"

requeue_self() {
  if [ "${AR_NO_REQUEUE:-0}" = "1" ]; then echo "ar190: requeue suppressed"; return; fi
  echo "ar190: wall or preemption reached; resubmitting to continue from $OUT"
  /cm/shared/apps/slurm/current/bin/sbatch \
    --qos="${AR_QOS:-$SLURM_JOB_QOS}" --partition=gpuq --account=cshlsbs \
    --gres=gpu:1 ${AR_CONSTRAINT:+--constraint=$AR_CONSTRAINT} --exclude=bamgpu23 \
    --time="${AR_TIME:-2-00:00:00}" --array="${SLURM_ARRAY_TASK_ID}" \
    --export=ALL,AR_D="$D" "$KOO/bin/ar190_600k.sbatch" || echo "ar190: resubmit failed"
}
trap requeue_self USR1

.venv/bin/python -m albench.arch_search.arch_autoresearch "${ARGS[@]}" "${EXTRA[@]}" &
LOOP_PID=$!
wait $LOOP_PID
RC=$?
if [ $RC -ne 0 ]; then requeue_self; fi

# Verify from the cell's OWN artefacts that the knobs bit. A launcher that prints what it
# meant to pass is exactly what hid the AR_PER/AR_ROUNDS clobber, the sonnet default and the
# unset RC mode for 139 cells.
.venv/bin/python - "$OUT" "$ROUNDS" "$PER" "$ELITES" <<'PY'
import glob, json, sys
from pathlib import Path
out, rounds, per, elites = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
cfg = json.load(open(out / "config.json")) if (out / "config.json").exists() else {}
a = cfg.get("args", {})
bad = [f"{k}: config says {a.get(k)!r}, cell meant {v!r}"
       for k, v in (("rounds", rounds), ("per_round", per), ("elites", elites))
       if a.get(k) != v]
for k, v in (("AL_RC_MODE", "aug"), ("flank_ctx", 20), ("shift_max", 10)):
    if a.get("harness", {}).get(k) != v:
        bad.append(f"harness {k}: {a.get('harness', {}).get(k)!r}, wanted {v!r}")
if cfg.get("LLM_MODEL") != "claude-opus-4-5":
    bad.append(f"LLM_MODEL {cfg.get('LLM_MODEL')!r}")
metas = []
for m in glob.glob(str(out / "*_meta.json")):
    try:
        metas.append(json.load(open(m)))
    except Exception:
        pass
tr = [m for m in metas if m.get("val_pearson") is not None]
if tr:
    eps = [m.get("epochs_trained") for m in tr if m.get("epochs_trained")]
    vp = sorted(m["val_pearson"] for m in tr)
    trunc = sum(1 for m in tr if m.get("truncated_by_time"))
    print(f"ar190: {len(tr)} trained, epochs {min(eps, default='?')}-{max(eps, default='?')}, "
          f"{trunc} truncated by the time cap, val_pearson max {vp[-1]:.4f} median {vp[len(vp)//2]:.4f}")
else:
    print(f"ar190: {len(metas)} metas, none scored yet")
if bad:
    raise SystemExit("ar190: CONFIG MISMATCH -- " + "; ".join(bad))
PY
echo "ar190 $TAG done"
