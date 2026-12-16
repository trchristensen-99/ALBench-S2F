#!/bin/bash
# ac136: the acceptance tests the architecture procedure has to pass before the big run.
#
# Two properties are being asserted every time a reservoir is compared, and neither has been
# measured.
#
# UNBIASED. If the search is run per corpus, a corpus's score mixes "this corpus is
# informative" with "the search happened to do well here" -- and that contaminates the
# reservoir comparison the study rests on. Cells 0-8 are a transfer matrix: architectures
# discovered on each of three corpora, trained and stacked on each of the three. The
# diagnostic is the HOME-FIELD ADVANTAGE, mean(diagonal) - mean(off-diagonal). If it is
# within replicate noise the procedure is unbiased; if it is positive, every per-corpus
# search inflates its own corpus and reservoir rankings taken that way are not trustworthy.
# Rank preservation matters more than the mean: what the study needs is that the ORDER of
# corpora is the same whichever architecture set scores them.
#
# RELIABLE. Cells 9-14 build a menu from each independent repeat of the same search and
# stack it on its own corpus. The quantity is the spread of the ENSEMBLE across repeats, not
# of single models: a procedure whose individual models vary but whose ensemble does not is
# fine, and the single-model figure (sd about 0.008) says nothing about that.
#
# The third test -- regret against the union ceiling -- is pure analysis over members these
# cells and me132 leave on disk, so it needs no GPU of its own and runs afterwards.
#
# Menus are built inside the cell from the run directories, so a cell records exactly which
# runs it drew from and nothing depends on a build step having been run earlier by hand.
#SBATCH --job-name=ac136
#SBATCH --partition=gpuq
#SBATCH --account=cshlsbs
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G   # measured: menu training plus menu building
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/ac136_%A_%a.log
set -euo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
cd "$REPO"
export PYTHONPATH="$PWD:$PWD/experiments" ALBENCH_REPO="$REPO"
export ALBENCH_EVAL_MULTICELL="$KOO/eval_multicell"
export MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp HP_ALLOW_UNSTAMPED=1
mkdir -p "$KOO/logs" "$KOO/outputs/ac136" "$KOO/menus" /tmp/$USER/mpl /tmp/$USER/tmp

D=10000
CORPORA=(genomic evoaug_paper2023 hg38_random)
# ar129 cells 2 and 3 are ctx1_ep0 rep1 and rep2; a search on a non-genomic corpus appends
# its name to the tag.
runs_glob () {  # $1 = corpus, $2 = rep ("1", "2", or "[12]" for both)
  # The genomic pattern must END at the replicate. `ctx1_ep0_rep*` also matches
  # ctx1_ep0_rep2_ema0.99 and ctx1_ep0_rep1_on-hg38_random, so the "genomic" menu was being
  # built from architectures found on the OTHER corpora -- which erases the only distinction
  # the transfer matrix measures. The character class matches the replicate and nothing after it.
  if [ "$1" = "genomic" ]; then echo "$KOO/outputs/ar129/ctx1_ep0_rep$2"
  else echo "$KOO/outputs/ar129/ctx1_ep0_rep$2_on-$1"; fi
}

i=$SLURM_ARRAY_TASK_ID
if [ "$i" -lt 9 ]; then
  SRC=${CORPORA[$(( i / 3 ))]}; EVAL=${CORPORA[$(( i % 3 ))]}; REPG="[12]"
  TAG="transfer_from-${SRC}_on-${EVAL}"
else
  # AC_REP_OFFSET reaches the later search repeats. Two points are a range; the spread this
  # test exists to measure needs more, and on genomic that range was 0.0299 -- larger than
  # the composition gaps the main run has to resolve.
  j=$(( i - 9 )); SRC=${CORPORA[$(( j / 2 ))]}; EVAL=$SRC
  REPG=$(( (j % 2) + 1 + ${AC_REP_OFFSET:-0} ))
  TAG="reliability_${SRC}_rep${REPG}"
fi

MENU="$KOO/menus/ac136_${SRC}_rep$(echo "$REPG" | tr -d "[]" | sed "s/12/all/").json"
GLOB=$(runs_glob "$SRC" "$REPG")
# --per-run-extra caps how much one run may contribute so a single lucky search cannot fill
# the menu. With only two runs per corpus the default of 2 caps the menu at six entries, so
# it is raised to give ten from each -- still an even split, not one run dominating.
.venv/bin/python scripts/analysis/build_menu_from_runs.py --runs "$GLOB" \
  --total 20 --per-run-extra 9 --out "$MENU"

POOL="$REPO/outputs/grid_pools/k562_nested/${EVAL}_d${D}.npz"
[ -f "$POOL" ] || { echo "ac136: no pool $POOL"; exit 1; }
OUT="$KOO/outputs/ac136/$TAG"
echo "ac136 $TAG: menu from $SRC -> trained on $EVAL"

# --menu belongs to the `menu` parser, BEFORE the subcommand: `albench menu --menu X train`.
# Passing it after `train` is an unrecognized argument and killed all fifteen cells.
.venv/bin/python -m albench.cli menu --menu "$MENU" train \
  --pool "$POOL" --size "$D" --seeds 1 --out "$OUT"
.venv/bin/python -m albench.cli menu stack --out "$OUT" --size "$D" || \
  echo "ac136: stacking failed; members are on disk and can be stacked later"

# Record the pairing in the cell, so the matrix can be read without re-deriving the index.
.venv/bin/python - "$OUT" "$SRC" "$EVAL" "$MENU" <<'PY'
import glob, json, sys
from pathlib import Path
out, src, ev, menu = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
n = len(glob.glob(str(out / "members/*.json")))
(out / "pairing.json").write_text(json.dumps(
    {"searched_on": src, "trained_on": ev, "menu": menu, "n_members": n,
     "is_diagonal": src == ev}, indent=1))
print(f"ac136: {n} members, searched_on={src} trained_on={ev} diagonal={src == ev}")
if n == 0:
    raise SystemExit("ac136: no members trained")
PY
echo "ac136 $TAG done"
