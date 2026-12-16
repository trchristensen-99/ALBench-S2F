#!/bin/bash
# pm125 (Stage B): leave-one-out margins, mixture proportions, the rule axis, and replicates.
#
# Stage A established the lever order -- composition beats the rule beats pool size -- and
# that size acts almost entirely THROUGH composition except on OOD. The four things it could
# not answer are exactly this manifest: what a reservoir is worth AT THE MARGIN of a mixture
# (not alone), whether proportions matter once membership is fixed, whether any rule beats
# epistemic now that the diversity family is affordable, and whether Stage A's OOD ranking
# survives an independently generated pool.
#
# The cell list lives in stageB_manifest.tsv rather than in index arithmetic here: the design
# is heterogeneous, and a grid whose membership can only be recovered by re-deriving divmod by
# hand is a grid nobody can check.
#SBATCH --job-name=pm125
#SBATCH --partition=gpuq
#SBATCH --account=cshlsbs
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G   # measured: peak 27.9G across the stages that share this runner
#SBATCH --time=1-00:00:00
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/pm125_%A_%a.log
set -euo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
cd "$REPO"
export PYTHONPATH="$PWD:$PWD/experiments" ALBENCH_REPO="$REPO"
export ALBENCH_EVAL_MULTICELL="$KOO/eval_multicell"
export MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp HP_ALLOW_UNSTAMPED=1
mkdir -p "$KOO/logs" "$KOO/outputs/pm125" /tmp/$USER/mpl /tmp/$USER/tmp

# Manifest and output root are overridable so a later stage reuses this runner rather than
# forking it: the cell body is identical and only the cell list differs.
MAN="${PM_MANIFEST:-$KOO/bin/stageB_manifest.tsv}"
OUTROOT="${PM_OUT:-pm125}"
SEEDBASE="${PM_SEEDBASE:-125}"
mkdir -p "$KOO/outputs/$OUTROOT"
LINE=$(sed -n "$(( SLURM_ARRAY_TASK_ID + 1 ))p" "$MAN")
[ -n "$LINE" ] || { echo "pm125: no manifest row $SLURM_ARRAY_TASK_ID"; exit 1; }
IFS=$'\t' read -r TAG SRC WEIGHTS SZ RULE REP EXTRA <<<"$LINE"
# The manifest writes "-" for an absent value: tab is IFS whitespace, so a genuinely empty
# column would collapse and shift every later one left -- which reads as a valid row.
[ "$WEIGHTS" = "-" ] && WEIGHTS=""
[ "$EXTRA" = "-" ] && EXTRA=""
[ -n "$TAG" ] && [ -n "$SRC" ] && [ -n "$SZ" ] && [ -n "$RULE" ] && [ -n "$REP" ] || {
  echo "pm125: malformed manifest row $SLURM_ARRAY_TASK_ID: $LINE"; exit 1; }
echo "pm125 cell $SLURM_ARRAY_TASK_ID: tag=$TAG rule=$RULE size=$SZ rep=$REP weights=${WEIGHTS:-equal}"

# Overridable so the same runner serves both scales. The 30k default is Stage A/B's, where
# the selection is half the corpus so composition acts undiluted; a 300k seed with a 150k
# selection is the main run's shape, where it is a third.
SEEDN="${PM_SEEDN:-30000}"; STEP="${PM_STEP:-30000}"
# A scaling ladder needs a different step per cell, not one for the whole array. If a
# _steps.tsv sits beside the manifest, line N gives this cell's step; otherwise PM_STEP
# applies as before and nothing changes for the grids already using it.
STEPFILE="${MAN%.tsv}_steps.tsv"
if [ -f "$STEPFILE" ]; then
  S_=$(sed -n "$(( SLURM_ARRAY_TASK_ID + 1 ))p" "$STEPFILE")
  [ -n "$S_" ] && STEP="$S_"
fi
N=$(( SEEDN + STEP ))
BANKFILE="$KOO/outputs/pm124/bank_path_rep${REP}.txt"
[ -f "$BANKFILE" ] || BANKFILE="$KOO/outputs/pm124/bank_path.txt"
[ -f "$BANKFILE" ] || { echo "pm125: no bank for rep $REP"; exit 1; }
BANK=$(cat "$BANKFILE")

# Pools are keyed by what defines them -- membership, proportions, size, replicate -- so two
# cells that differ in any of those cannot collide on one cached file.
WKEY=$(echo "${WEIGHTS:-equal}" | tr ',' '-')
POOL="$KOO/pools/pm125_$(echo "$SRC" | md5sum | cut -c1-8)_${WKEY}_${SZ}_s${SEEDN}_rep${REP}.npz"
if [ ! -f "$POOL" ]; then
  .venv/bin/python "$KOO/bin/build_mix_pool.py" --big "$KOO/pools/big10M_rep${REP}.npz" \
    --seed-n "$SEEDN" --size "$SZ" --sources "$SRC" ${WEIGHTS:+--weights "$WEIGHTS"} --out "$POOL"
fi

SEL="$KOO/pools/sel_${OUTROOT}_${TAG}_n${STEP}.npz"
if [ ! -f "$SEL" ]; then
  # shellcheck disable=SC2086 -- EXTRA is a deliberate word-split of the manifest's flags
  .venv/bin/python -m albench.acquisition.run_al \
    --pool "$POOL" --seed-size "$SEEDN" --cap "$SZ" --bank "$BANK" \
    --method "$RULE" --select "$STEP" --seed 0 --out "$SEL" $EXTRA
fi
.venv/bin/python - "$POOL" "$SEL" "$SRC" "$SZ" "$SEEDN" "$RULE" <<'PY'
import collections, json, sys
import numpy as np
pool, sel, src, sz, seed_n, rule = sys.argv[1:7]
z = np.load(pool, allow_pickle=True)
if str(z["composition"]) != src or int(z["pool_size"]) != int(sz):
    raise SystemExit(f"pm125: pool is {z['composition']}@{z['pool_size']}, cell wants {src}@{sz}")
m = json.load(open(sel.replace(".npz", "_meta.json")))
got = m.get("candidates_scored")
if got is not None and got < int(sz) * 0.999:
    raise SystemExit(f"pm125: scored {got:,} of {sz} -- this cell is mislabelled")
# BatchBALD and BADGE can return a full, plausible batch while selecting at random. If the
# run recorded how many picks were actually informative, hold it to that here rather than
# discovering it when the numbers look merely unremarkable.
ni = m.get("n_informative_")
if ni is not None and ni < int(m.get("n_select", 0)) * 0.5:
    print(f"pm125: WARNING {rule} reports only {ni} informative picks of {m.get('n_select')}")
picked = np.asarray(np.load(sel, allow_pickle=True)["source"], dtype=object)[int(seed_n):]
c = collections.Counter(picked)
print(f"pm125: {got:,} scored; selected " +
      "  ".join(f"{k}:{100 * v / len(picked):.1f}" for k, v in sorted(c.items())))
PY

LAB="$KOO/pools/lab_${OUTROOT}_${TAG}_n${STEP}.npz"
if [ ! -f "$LAB" ]; then
  .venv/bin/python scripts/label_pool_multicell.py label \
    --in "$SEL" --outdir "$KOO/pools" --cells k562 --mode ensemble
  .venv/bin/python - "$SEL" "$KOO/pools/$(basename "$SEL" .npz).multicell.npz" "$LAB" <<'PY'
import sys
import numpy as np
sel, lab, out = sys.argv[1:4]
r, z = np.load(sel, allow_pickle=True), np.load(lab, allow_pickle=True)
seed_y = np.asarray(r["oracle_labels"], np.float32)
y = np.where(np.isfinite(seed_y), seed_y, np.asarray(z["k562_label"], np.float32))
if not np.isfinite(y).all():
    raise SystemExit("pm125: labels still non-finite after relabelling")
np.savez_compressed(out, sequences=np.asarray(r["sequences"], dtype=object), oracle_labels=y,
                    oracle_id=np.array("oracle_v3"), strategy=str(r["strategy"]), seed=int(r["seed"]))
print(f"wrote {out}: {len(y):,} rows, all labelled")
PY
fi

# Same recipe and seed scheme as Stage A, so the two grids are directly comparable. OOD's
# seed sd is ~8x every other endpoint, so this takes three seeds rather than two.
.venv/bin/python scripts/program_oct22/bench33_legnet.py \
  --D "$N" --cfg "${PM_CFG:-e500_wd2}" \
  --seeds "0=${SEEDBASE}${SLURM_ARRAY_TASK_ID}01,1=${SEEDBASE}${SLURM_ARRAY_TASK_ID}02,2=${SEEDBASE}${SLURM_ARRAY_TASK_ID}03" \
  --ctx 20 --pool "$LAB" --out-root "$KOO/outputs/${OUTROOT}/${TAG}"
echo "pm125 $TAG done"
