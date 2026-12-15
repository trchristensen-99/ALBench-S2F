#!/bin/bash
# me128: the menu-vs-LegNet comparison, run at a matched training budget for the first time.
#
# Every menu v1c entry pins its own epochs -- 60 twelve times, 80 six times, 70 twice -- and
# the per-size horizon only applies to a config that states none, so the horizon added on
# Dec 2 never reached any of them. The newest menu run on disk is Nov 25 and trained to 60-80
# epochs; the tuned LegNet it is benchmarked against runs 500 at 30k and 800 at 10k. The
# documented conclusion that LegNet beats the menu at 30k and 100k therefore compares an
# eightfold difference in budget, not two families of architecture.
#
# AL_MENU_FORCE_EPOCHS replaces those pinned values with the per-size horizon. Both arms then
# see the same data, the same input standard and the same number of epochs, and the only
# remaining difference is the architecture -- which is the comparison everything downstream
# has been assuming was already made.
#
# This gates real work. Diverse ensembles are the mechanism for the diversity-acquisition
# extension (a bank's embed() currently reads member 0 only, so acquisition sees one model
# however many are trained). If the menu is competitive at a fair budget that extension is
# worth building; if it still loses, the ensemble has to come from somewhere else, and it is
# much better to learn that now than after building on top of it.
#SBATCH --job-name=me128
#SBATCH --partition=gpuq
#SBATCH --account=cshlsbs
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G   # measured: peak 4.1G
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/me128_%A_%a.log
set -euo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
cd "$REPO"
export PYTHONPATH="$PWD:$PWD/experiments" ALBENCH_REPO="$REPO"
export ALBENCH_EVAL_MULTICELL="$KOO/eval_multicell"
export MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp HP_ALLOW_UNSTAMPED=1
mkdir -p "$KOO/logs" "$KOO/outputs/me128" /tmp/$USER/mpl /tmp/$USER/tmp

SIZES=(10000 30000 100000)
i=$SLURM_ARRAY_TASK_ID
D=${SIZES[$(( i % 3 ))]}
ARM=$(( i / 3 ))          # 0 = menu at the pinned 60-80 epochs, 1 = menu at the tuned horizon
if [ "$ARM" -eq 0 ]; then
  export AL_MENU_FORCE_EPOCHS=0; TAG="pinned_d${D}"
else
  export AL_MENU_FORCE_EPOCHS=1; TAG="forced_d${D}"
fi

# A nested prefix of the canonical genomic pool, so the two arms and the LegNet reference all
# train on exactly the same rows.
POOL="$KOO/pools/me128_genomic_d${D}.npz"
if [ ! -f "$POOL" ]; then
  .venv/bin/python - "$KOO/pools/big10M_rep1.npz" "$D" "$POOL" <<'PY'
import sys
import numpy as np
big, n, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
z = np.load(big, allow_pickle=True)
y = np.asarray(z["oracle_labels"], np.float32)[:n]
if not np.isfinite(y).all():
    raise SystemExit(f"the first {n:,} rows of {big} are not all labelled")
np.savez_compressed(out, sequences=np.asarray(z["sequences"], dtype=object)[:n],
                    oracle_labels=y, oracle_id=np.array("oracle_v3"),
                    strategy=str(z.get("strategy", "")), seed=int(z["seed"]))
print(f"{out}: {n:,} labelled rows")
PY
fi

echo "me128 $TAG: AL_MENU_FORCE_EPOCHS=${AL_MENU_FORCE_EPOCHS}"
.venv/bin/python -m albench.cli menu train \
  --pool "$POOL" --size "$D" --seeds 2 --out "$KOO/outputs/me128/${TAG}"

# Confirm the horizon the members ACTUALLY trained to, rather than the one the flag asked
# for. An arm that silently kept 60 epochs would look like a null result for the fix.
.venv/bin/python - "$KOO/outputs/me128/${TAG}" "$ARM" "$D" <<'PY'
import glob, json, sys
from pathlib import Path
out, arm, d = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
ep = []
for m in glob.glob(str(out / "**/*_meta.json"), recursive=True):
    j = json.load(open(m))
    for k in ("epochs", "n_epochs", "max_epochs"):
        if k in j:
            ep.append(j[k])
            break
        if isinstance(j.get("cfg"), dict) and k in j["cfg"]:
            ep.append(j["cfg"][k])
            break
if not ep:
    raise SystemExit("me128: no member meta recorded an epoch count; cannot verify the arm")
want = {10_000: 800, 30_000: 500, 100_000: 500}[d]
lo, hi = min(ep), max(ep)
print(f"me128: {len(ep)} members, epochs {lo}-{hi} (arm {'forced' if arm else 'pinned'}, target {want})")
if arm == 1 and hi < want * 0.9:
    raise SystemExit(f"me128: forced arm trained to {hi}, not the {want} it asked for -- flag inert")
if arm == 0 and lo > 100:
    raise SystemExit(f"me128: pinned arm trained to {lo}; it was supposed to keep 60-80")
PY
echo "me128 $TAG done"
