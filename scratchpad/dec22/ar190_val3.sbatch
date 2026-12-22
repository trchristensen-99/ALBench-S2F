#!/bin/bash
# Add the SK-N-SH condition to the canonical multi-condition validation set.
#
# A multi-condition training pool is loaded against CACHE/chr_val_ref_only.multicell.npz by
# name; the loader asks that file for exactly the columns the training pool declares and
# stops if one is missing. The file built this morning carries K562 and HepG2 only, so a
# three-condition pool cannot be validated until this runs.
#
# It writes to a SIDE directory. The canonical file is replaced by ar190_val3_merge.py only
# after that script has checked, column by column, that the re-labelled K562 and HepG2 agree
# with the ones already in use -- a validation set is the one artefact every run in flight is
# reading, and it must not change underneath them.
#SBATCH --job-name=ar190val3
#SBATCH --partition=gpuq
#SBATCH --account=cshlsbs
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/ar190_val3_%j.log
set -euo pipefail
cd /grid/wsbs/home_norepl/christen/ALBench-S2F
export PYTHONPATH="$PWD:$PWD/experiments" HP_ALLOW_UNSTAMPED=1
export MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp
mkdir -p /tmp/$USER/mpl /tmp/$USER/tmp /grid/koo/home/christen/nov25_extra/val3
.venv/bin/python scripts/label_pool_multicell.py label \
  --in outputs/chr_split_cache/chr_val_ref_only.npz \
  --outdir /grid/koo/home/christen/nov25_extra/val3 --mode oof --cells k562,hepg2,sknsh
echo "ar190val3: done"
