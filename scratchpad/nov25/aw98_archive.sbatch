#!/bin/bash
# aw98: archive every trained student's weights, verified, with provenance.
#
# 2,128 .pt files across five output roots, about 9.9 GB, on a filesystem that has been at
# 96-100% inodes all week, with nothing saying which file belongs to which experiment.
# This consolidates them to one compressed npz per cell plus a manifest carrying recipe,
# corpus size, pool, seed and a digest, and re-reads every archive to confirm it matches
# the source bit for bit before recording it as archived.
#
# NOTHING IS DELETED. The originals stay where they are; this only adds a durable copy.
# Pruning 2,128 files down to ~500 would return real inodes to a filesystem that needs
# them, but deleting trained weights is not a call to make without asking.
#
# CPU, not GPU: this is file IO and compression. It holds no card.
#SBATCH --job-name=aw98
#SBATCH --partition=cpuq
#SBATCH --account=cshlsbs
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=12:00:00
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/aw98_%j.log
set -euo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
cd "$REPO"
export PYTHONPATH="$PWD:$PWD/experiments" TMPDIR=/tmp/$USER/tmp
mkdir -p "$KOO/logs" "$KOO/weights_archive" /tmp/$USER/tmp

.venv/bin/python "$KOO/bin/archive_weights.py" \
  --out "$KOO/weights_archive" \
  --roots "$KOO/outputs" "$REPO/outputs/wed41" "$REPO/outputs/menu_retrain_v0" \
          "$REPO/outputs/acq52" "$REPO/outputs/acq42"

echo "=== manifest summary ==="
.venv/bin/python - <<'PY'
import json
m = json.load(open("/grid/koo/home/christen/nov25_extra/weights_archive/MANIFEST.json"))
print(f"cells {m['n_cells']:,}  members {m['n_members']:,}  "
      f"{m['bytes_in']/2**30:.2f} GB -> {m['bytes_out']/2**30:.2f} GB  "
      f"all_verified={m['all_verified']}")
seen = {}
for c in m["cells"]:
    seen.setdefault(c.get("cfg", "?"), 0)
    seen[c.get("cfg", "?")] += 1
print("by recipe:", dict(sorted(seen.items(), key=lambda kv: -kv[1])))
if m["failures"]:
    print("FAILURES:", m["failures"][:10])
PY
echo "aw98 done"
