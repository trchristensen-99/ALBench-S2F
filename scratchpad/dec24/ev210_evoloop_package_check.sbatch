#!/bin/bash
#SBATCH --job-name=ev210
#SBATCH --partition=cpuq
#SBATCH --qos=cpuq_base
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=/grid/wsbs/home_norepl/christen/ALBench-S2F/scratchpad/dec24/logs/ev210_%j.log
#
# Does the packaged evoloop scaffold work from a CLEAN checkout, on CPU, with no API key?
#
# Four questions, in the order a collaborator hits them:
#   1. is the evoloop we have the unmodified upstream tarball?
#   2. does evoloop itself run end to end from that clean tree (its own toy example)?
#   3. what does `evoloop init --source` actually produce -- the README's copy steps depend
#      on the answer, and the documentation is ambiguous about whether --source lands at
#      base/ or base/<name>/;
#   4. does OUR yeast evaluator train a design, through albench.yeast.harness.train_student
#      and the new on_epoch hook, and write a result evoloop can read?
#
# Nothing here needs a GPU: the yeast run is 400 rows for 2 epochs. It proves the plumbing,
# not the model.
set -u
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
EV=/grid/koo/home/christen/evoloop-main
VENV=/grid/koo/home/christen/evoloop_venv
W=/tmp/$USER/ev210.$SLURM_JOB_ID
mkdir -p "$W" "$REPO/scratchpad/dec24/logs"
export MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp
mkdir -p "$MPLCONFIGDIR" "$TMPDIR"

echo "################ 1. is evoloop-main the unmodified tarball?"
mkdir -p "$W/clean"
tar xzf /grid/koo/home/christen/evoloop.tgz -C "$W/clean"
CLEAN=$(find "$W/clean" -maxdepth 1 -mindepth 1 -type d | head -1)
echo "clean tree: $CLEAN"
diff -r --brief "$CLEAN" "$EV" 2>&1 \
  | grep -v "pytest_cache\|egg-info\|__pycache__\|DS_Store\|/\._" | head -20
echo "(no lines above = the installed tree is the tarball)"
head -3 "$CLEAN/LICENSE"

echo "################ 2. does evoloop run from the clean tree?  (its own example, no API key)"
cd "$W" || exit 1
export PYTHONPATH="$CLEAN"
"$VENV/bin/python" -c "import evoloop, sys; print('evoloop from', evoloop.__file__)"
"$VENV/bin/python" -m evoloop example demo                       || echo "FAIL example"
"$VENV/bin/python" -m evoloop brief demo --confirm "ev210 check" || echo "FAIL confirm"
"$VENV/bin/python" -m evoloop run demo --name first              || echo "FAIL run"
"$VENV/bin/python" -m evoloop leaderboard demo --name first      || echo "FAIL leaderboard"

echo "################ 3. what does \`evoloop init --source\` produce?"
"$VENV/bin/python" -m evoloop init tst --source "$REPO/evoloop_search/yeast/base" \
  || echo "FAIL init"
find "$W/tst" -type f | sed "s|$W/||" | sort | head -20
unset PYTHONPATH

echo "################ 4. our yeast evaluator, end to end on CPU"
S="$W/ysearch"
mkdir -p "$S/adapter" "$S/out"
cp "$CLEAN/evoloop/evojob.py"                      "$S/adapter/evojob.py"
cp "$REPO/evoloop_search/yeast/adapter/run.py"     "$S/adapter/run.py"
cp "$REPO/evoloop_search/yeast/base/model.py"      "$S/model.py"
CORPUS=$REPO/outputs/yeast_corpus/random_d30000.npz
[ -f "$CORPUS" ] || CORPUS=$REPO/outputs/yeast_corpus/random_d100000.npz
VAL=$(ls "$REPO"/outputs/yeast_corpus/val_*.npz 2>/dev/null | head -1)
echo "corpus=$CORPUS"
echo "val=$VAL"
cd "$S" || exit 1
export ALBENCH_REPO="$REPO" EVO_OUT_DIR="$S/out" EVO_SEED=0 EVO_ALLOWANCE=2
export EVO_CORPUS="$CORPUS" EVO_VAL="$VAL" EVO_D=400 EVO_PANEL=none EVO_RECIPE=smoke
PYTHONPATH="$S/adapter" "$REPO/.venv/bin/python" adapter/run.py || echo "FAIL evaluator"
echo "---- result.json"
cat "$S/out/result.json" 2>&1 | head -40
echo "---- artefacts written beside it (what ar195_*/yd203 read)"
ls "$S/out"
"$REPO/.venv/bin/python" -c "
import json,sys
m=json.load(open('$S/out/r00_menu_000_meta.json'))
print({k:m.get(k) for k in ('task','arch','n_params','best_epoch','epochs_run','stopped_by_caller','val_pearson')})
print('input:', m['hparams']['input_length'], 'ch', m['hparams']['input_channels'])
" 2>&1 | head

echo "################ 5. what a real agent-backed search of this kind cost us"
"$REPO/.venv/bin/python" "$REPO/scratchpad/dec24/ev210_cost_summary.py" \
  /grid/koo/home/christen/evo_cc24/runs/main \
  /grid/koo/home/christen/evo_cc24_r2/runs/main \
  /grid/koo/home/christen/evo_cc24_r3/runs/main \
  /grid/koo/home/christen/evo_lin24/runs/main \
  /grid/koo/home/christen/evo_cc52/runs/main

echo "################ done; scratch was $W"
