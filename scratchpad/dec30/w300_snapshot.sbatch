#!/bin/bash
# w300: pin a code snapshot for the Dec-30 multi-axis architecture waves.
#
# WHY A SNAPSHOT AT ALL. The waves below run for hours to days and must not change meaning
# half way through. y230 established the pattern ($K/y230/repo, PINNED_SHA 66b8608) and it is
# the reason the 39 y230 cells are comparable with each other. The same discipline here.
#
# WHY NOT REUSE THE y230 SNAPSHOT. It was checked and it cannot serve these waves:
#   grep '"D": args.D'      $K/y230/repo/albench/arch_search/arch_autoresearch.py -> absent
#   grep -c shift_max_used  $K/y230/repo/albench/arch_search/arch_autoresearch.py -> 0
# Those two stamps are exactly what the verification for these waves has to read. Without
# `shift_max_used` a yeast run cannot PROVE from its own artefacts that it trained on the
# 150 bp window rather than 150 bp padded with +-10 zeros, and without `D` the cap audit
# matches zero metas and exits 0 -- which is the bug that made time_budget.py's own constants
# unauditable (0 of 682 ar195, 0 of 247 y230).
#
# WHY THE WORKING TREE AND NOT HEAD. The cluster repo is at 4538d7aa with 8 modified files,
# and the two that matter -- arch_autoresearch.py and time_budget.py -- are modified in the
# direction we want: they ADD the `D`/`n_train` stamps and the 2026-12-27 re-measurement note.
# The snapshot therefore pins the WORKING TREE, and records both the sha AND a digest of the
# uncommitted diff, so "what code produced this" is answerable from the artefact rather than
# from whatever the tree happens to look like later.
#
# RUN AS A JOB, NOT ON THE LOGIN NODE. ~1 GB of copying is not login-node work; the standing
# rule after the penalty3 incident is that analysis and bulk I/O are sbatch'd. cpuq/cpuq_base
# is priority 900 with a 2-day wall, so this starts effectively immediately.
#SBATCH --job-name=w300snap
#SBATCH --partition=cpuq
#SBATCH --account=cshlsbs
#SBATCH --qos=cpuq_base
# Set in the same breath as the QoS: cpuq_base MaxWall is 2-00:00:00, so 1 h clears it.
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/%x_%j.log
set -uo pipefail
SRC=/grid/wsbs/home_norepl/christen/ALBench-S2F
K=/grid/koo/home/christen/nov25_extra
DST=$K/w300/repo

mkdir -p "$DST" "$K/logs" || exit 1

# CODE ONLY, AND THE TWO DATA TREES THE PINNED CODE ACTUALLY READS.
#
# `data/` is BOTH an importable Python package (data/*.py: base, loaders, k562, yeast, ...) AND
# a 114 GB asset store, of which data/external alone is 103 GB and data/boda2_eval_venv 8.6 GB.
# A naive `--exclude outputs` snapshot therefore tries to copy 114 GB; the first attempt at this
# script did exactly that and was cancelled after 10 minutes. The y230 snapshot that has been
# serving since Dec 24 is 995 MB and keeps data/*.py plus data/yeast/ (804 MB) -- that is the
# shape mirrored below.
#
# WHY data/yeast IS KEPT BUT THE HUMAN ASSET DIRS ARE NOT. The yeast wave runs with REPO_ROOT
# resolving to the SNAPSHOT (it cd's there and the snapshot owns a pyproject.toml), so its data
# must be inside. The human wave sets ALBENCH_REPO to the LIVE repo precisely so its multi-GB
# assets resolve there and need not be duplicated. Pools and eval panels are passed as absolute
# paths in both cases, as every previous wave has done.
#
# Three excludes are inherited from y230's snapshot and are not incidental: external/,
# boda2-main/ and attic/ are vendored third-party trees and dead code that nothing on either
# training path imports.
rsync -a --delete \
  --exclude '.git' \
  --exclude '.venv' \
  --exclude 'wandb' \
  --exclude 'outputs' \
  --exclude 'data' \
  --exclude 'external' \
  --exclude 'boda2-main' \
  --exclude 'attic' \
  --exclude 'cluster_live' \
  --exclude 'results' \
  --exclude '__pycache__' \
  --exclude '*.pyc' \
  "$SRC/" "$DST/" || { echo "w300snap: rsync FAILED"; exit 1; }

# data/ in two explicit pieces, so a new multi-GB directory appearing under data/ later can
# never silently join the snapshot.
mkdir -p "$DST/data" || exit 1
rsync -a "$SRC"/data/*.py "$DST/data/" || { echo "w300snap: data/*.py rsync FAILED"; exit 1; }
rsync -a --delete "$SRC/data/yeast/" "$DST/data/yeast/" || {
  echo "w300snap: data/yeast rsync FAILED"; exit 1; }

# The yeast corpora are small (<60 MB total) and ARE part of the experiment's definition:
# pinning them means a later re-read of pair_GluGly_d100000.npz is the same bytes the search
# trained on.
mkdir -p "$DST/outputs/yeast_corpus" || exit 1
rsync -a "$SRC/outputs/yeast_corpus/" "$DST/outputs/yeast_corpus/" || {
  echo "w300snap: yeast corpus rsync FAILED"; exit 1; }

cd "$SRC" || exit 1
SHA=$(git rev-parse HEAD)
DIRTY=$(git diff | md5sum | cut -d' ' -f1)
git diff > "$K/w300/working_tree.diff"
git status --porcelain > "$K/w300/working_tree.status"
printf '%s\n' "$SHA" > "$K/w300/PINNED_SHA"
cat > "$K/w300/PINNED_PROVENANCE.json" <<JSON
{
  "snapshot": "$DST",
  "source": "$SRC",
  "git_sha": "$SHA",
  "working_tree": "dirty",
  "working_tree_diff_md5": "$DIRTY",
  "working_tree_diff_file": "$K/w300/working_tree.diff",
  "why_working_tree": "the uncommitted edits ADD the per-model D/n_train stamps and the 2026-12-27 time_budget re-measurement note; both are required by this wave's verification",
  "built_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
  "slurm_job": "${SLURM_JOB_ID:-na}",
  "node": "$(hostname)"
}
JSON

# VERIFY THE SNAPSHOT RATHER THAN ASSUME IT. Each check names what it looked for, and the
# script exits non-zero if any fails -- a snapshot that silently lacks the stamps would make
# every downstream verification unprovable while every job still exited 0.
fail=0
chk() { # chk <label> <expected-min-count> <pattern> <file>
  n=$(grep -c -- "$3" "$4" 2>/dev/null || echo 0)
  if [ "$n" -ge "$2" ]; then echo "  OK   $1 (found $n)"; else
    echo "  FAIL $1 (found $n, need >= $2) in $4"; fail=$((fail+1)); fi
}
A=$DST/albench/arch_search/arch_autoresearch.py
echo "=== snapshot content checks ==="
chk "D stamp"            1 '"D": args.D'      "$A"
chk "n_train stamp"      1 '"n_train"'        "$A"
chk "shift_max_used"     2 'shift_max_used'   "$A"
chk "--task yeast"       1 'choices=\["k562", "yeast"\]' "$A"
chk "--base_cap_min"     1 'base_cap_min'     "$A"
chk "--requeue"          1 '"--requeue"'      "$A"
chk "yeast SHIFT_MAX=0"  1 'SHIFT_MAX = 0'    "$DST/albench/yeast/standard.py"
chk "human INPUT_LEN"    1 'INPUT_LEN = INSERT_LEN' "$DST/albench/arch_search/harness_standard.py"
echo "=== data package present (it is imported, not just read) ==="
for f in __init__.py yeast.py loaders.py k562.py; do
  if [ -s "$DST/data/$f" ]; then echo "  OK   data/$f"; else echo "  FAIL data/$f missing"; fail=$((fail+1)); fi
done
if [ -d "$DST/data/yeast" ]; then echo "  OK   data/yeast/ ($(du -sh "$DST/data/yeast" | cut -f1))"; else
  echo "  FAIL data/yeast/ missing -- the yeast path resolves its assets under the snapshot"; fail=$((fail+1)); fi
# The whole point of the rewrite: assert the snapshot did NOT swallow the 114 GB asset store.
SZ=$(du -sm "$DST" | cut -f1)
echo "  snapshot size: ${SZ} MB"
[ "$SZ" -lt 4096 ] || { echo "  FAIL snapshot is ${SZ} MB -- an asset tree was included by mistake"; fail=$((fail+1)); }
echo "=== corpora present ==="
for f in pair_GluGly_d100000.npz pair_GluGly_d30000.npz val_glugly20k.npz; do
  if [ -s "$DST/outputs/yeast_corpus/$f" ]; then
    echo "  OK   $f ($(stat -c%s "$DST/outputs/yeast_corpus/$f") bytes)"
  else echo "  FAIL $f missing"; fail=$((fail+1)); fi
done
echo "=== import check (snapshot, not the live repo) ==="
# `cd "$DST"` is load-bearing. Python puts the cwd at sys.path[0] for a script read from
# stdin, AHEAD of PYTHONPATH, and this block runs after `cd "$SRC"` above -- so without this
# the check imports the LIVE repo's albench and then asserts it came from the snapshot, which
# is how the first run of this job failed while the snapshot itself was perfectly good. The
# yeast wave likewise cd's into the snapshot, so this reproduces how the code will be imported
# rather than merely proving the files are on disk.
PY=$SRC/.venv/bin/python
cd "$DST" || exit 1
PYTHONPATH="$DST:$DST/experiments" "$PY" - <<'PYEOF'
import sys, albench, albench.core.time_budget as tb, albench.yeast.standard as ys
print("  albench:", albench.__file__)
assert "/w300/repo/" in albench.__file__, albench.__file__
print("  yeast SHIFT_MAX:", ys.SHIFT_MAX, " INPUT_LEN:", ys.INPUT_LEN, " CHANNELS:", ys.CHANNELS)
for D in (10_000, 30_000, 100_000, 300_000):
    print(f"  cap D={D:>7,}: H100 {tb.recommended_cap_min(D,'H100'):7.1f} min   "
          f"V100 {tb.recommended_cap_min(D,'V100'):7.1f} min")
PYEOF
[ $? -eq 0 ] || { echo "  FAIL import/cap check"; fail=$((fail+1)); }

echo "w300snap: sha=$SHA dirty_md5=$DIRTY failures=$fail"
[ "$fail" -eq 0 ] || exit 1
echo "w300snap: SNAPSHOT READY at $DST"
exit 0
