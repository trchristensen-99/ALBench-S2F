#!/bin/bash
# y230 preflight (CPU only): build the PINNED code+data snapshot the whole wave runs from,
# and refuse to let the wave start if anything in it is not what the design says it is.
#
# WHY A SNAPSHOT. Another agent is changing the yeast label source and the trainer's loss in
# the same repo while this wave runs. This wave's question is a PROPOSER-side one -- does the
# content of the prompt change what the search produces -- so every cell has to see the same
# training code and the same bytes of corpus. A cell that started before a loss change and one
# that started after would differ in the one way that is not the arm. The snapshot is taken
# from origin/main (committed code only, never the live working tree) plus an rsync of the two
# data directories, and every cell runs with REPO_ROOT pointing at it.
#
# The pin is a POINT IN TIME, not a rejection of that work: whatever is on origin/main when
# this job runs (at the time of writing, including "Train the yeast architecture search on
# real labels, and balance its loss") is in the snapshot, identically for all 18 cells, and
# anything committed afterwards is not. The sha is written to y230/PINNED_SHA and echoed by
# every array task, so which training code produced a number is answerable from the log.
# The contrast endpoint (r2_diff x var(diff)) is still reported as SECONDARY: its calibration
# is under active change next door, so it is the endpoint most likely to be superseded.
#SBATCH --job-name=y230pre
#SBATCH --partition=cpuq
#SBATCH --account=cshlsbs
#SBATCH --qos=cpuq_base
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/y230pre_%j.log
set -uo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
SNAP=$KOO/y230/repo
fail=0

echo "############ 0. the commit this wave is pinned to ############"
cd "$REPO"
git fetch origin main 2>&1 | tail -2
SHA=$(git rev-parse origin/main)
echo "pinned sha = $SHA"
echo "$SHA" > "$KOO/y230/PINNED_SHA" 2>/dev/null || { mkdir -p "$KOO/y230"; echo "$SHA" > "$KOO/y230/PINNED_SHA"; }

echo "############ 1. code snapshot from origin/main (NOT the working tree) ############"
rm -rf "$SNAP"; mkdir -p "$SNAP"
git archive "$SHA" | tar -x -C "$SNAP" || fail=1
test -f "$SNAP/pyproject.toml" || { echo "FAIL: no pyproject.toml in snapshot (REPO_ROOT would escape)"; fail=1; }

echo "############ 2. data snapshot (untracked, so it is copied, not archived) ############"
mkdir -p "$SNAP/data/yeast" "$SNAP/outputs/yeast_corpus"
rsync -a "$REPO/data/yeast/" "$SNAP/data/yeast/" || fail=1
rsync -a "$REPO/outputs/yeast_corpus/" "$SNAP/outputs/yeast_corpus/" || fail=1
ls -la "$SNAP/outputs/yeast_corpus/"

echo "############ 3. the snapshot is what imports, and the shapes are what the design says ############"
cd "$SNAP"
export PYTHONPATH="$SNAP:$SNAP/experiments" MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp
mkdir -p /tmp/$USER/mpl /tmp/$USER/tmp
"$REPO/.venv/bin/python" -I - "$SNAP" <<'PY' 2>&1 || fail=1
import hashlib
import sys

import numpy as np

snap = sys.argv[1]
sys.path.insert(0, snap)
sys.path.insert(1, snap + "/experiments")

import albench  # noqa: E402

# An editable install of the LIVE repo would quietly win over PYTHONPATH and the whole
# snapshot would be decoration. Assert, do not hope.
assert albench.__file__.startswith(snap), f"albench imported from {albench.__file__}, not {snap}"
print("albench imports from", albench.__file__)

from albench.arch_search.propose import build_arch_prompt  # noqa: E402

for name, cols in (("pair_GluGly_d30000.npz", 2), ("val_glugly20k.npz", 2)):
    p = f"{snap}/outputs/yeast_corpus/{name}"
    z = np.load(p, allow_pickle=True)
    y = z["oracle_labels"]
    got = 1 if y.ndim == 1 else y.shape[1]
    h = hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]
    print(f"  {name:28s} {str(y.shape):14s} cols={got} stamp={z['label_id']} sha256:{h}")
    assert got == cols, f"{name} has {got} label columns, design says {cols}"
    assert str(z["label_id"]) == "deboer_measured", f"{name} stamp is {z['label_id']}"

# The prompt the wave's CONTROL arm sends, rendered from the snapshot and printed in full, so
# "the proposer was told it was modelling yeast" is an artefact and not a claim. Until today a
# --task yeast run sent the K562 paragraph verbatim.
sys_p, user = build_arch_prompt(4, [], seq_len=150, D=30000, max_params=6_000_000,
                                task="yeast", n_out=2)
assert "S. cerevisiae" in user and "K562" not in user and "human" not in user, user[:400]
assert "(batch, 4, 150)" in user and "(batch,2)" in user
print("\n===== CONTROL-ARM PROMPT (round 0, no history) =====\n")
print(user)
PY

echo "############ 4. the two context files exist and are length-matched ############"
for f in y230_ctx_prixfixe.txt y230_ctx_placebo.txt; do
  p="$SNAP/scratchpad/dec24/$f"
  test -s "$p" || { echo "FAIL: missing $p"; fail=1; continue; }
  echo "  $f  $(wc -w < "$p") words  sha256:$(sha256sum "$p" | cut -c1-16)"
done

echo "y230 preflight fail=$fail"
exit $fail
