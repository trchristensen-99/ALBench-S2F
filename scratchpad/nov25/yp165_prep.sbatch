#!/bin/bash
# yp165 step 1: freeze both candidate pairs into npz, once, on CPU.
#
# Every training arm below reads these two files and nothing else. The alternative -- each of
# fifteen GPU jobs re-parsing a 3.6 GB text file and re-drawing its own split -- would spend
# GPU time on I/O and, worse, would let the splits drift between arms, so a difference between
# arms could be a difference of test set. Doing it once also means the sample of the Vaishnav
# training files is the SAME sample for every arm and seed, which is what makes the
# multi-task and single-task arms comparable at all.
#
# CPU partition on purpose: this is a text scan, and the GPU queue is the scarce resource.
#SBATCH --job-name=yp165prep
#SBATCH --partition=cpuq
#SBATCH --account=cshlsbs
#SBATCH --cpus-per-task=4
#SBATCH --mem=400G
#SBATCH --time=08:00:00
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/yp165_prep_%A_%a.log
set -euo pipefail
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
KOO=/grid/koo/home/christen/nov25_extra
cd "$REPO"
export PYTHONPATH="$PWD:$PWD/experiments" MPLCONFIGDIR=/tmp/$USER/mpl TMPDIR=/tmp/$USER/tmp
mkdir -p "$KOO/logs" "$KOO/outputs/yp165" "$KOO/pools/yp165" /tmp/$USER/mpl /tmp/$USER/tmp

i=${SLURM_ARRAY_TASK_ID:-0}

if [ "$i" = "0" ]; then
  F="$KOO/yeast_deboer/pair_GluGly.tsv"
  [ -f "$F" ] || { echo "yp165: missing $F"; exit 1; }
  .venv/bin/python "$KOO/bin/yp165_prep.py" deboer \
    --pair-file "$F" --n-train 300000 --n-test 50000 --seed 0 \
    --out "$KOO/pools/yp165/deboer_GluGly.npz"
else
  R=/grid/koo/home/christen/vaishnav2022
  for f in complex_media_training_data_Glu.txt defined_media_training_data_SC_Ura.txt \
           Native_complex.csv Native_defined.csv \
           Random_testdata_complex_media.txt Random_testdata_defined_media.csv; do
    [ -f "$R/$f" ] || { echo "yp165: missing $R/$f"; exit 1; }
  done
  if [ "$i" = "1" ]; then
    .venv/bin/python "$KOO/bin/yp165_prep.py" vaishnav \
      --root "$R" --n-train 300000 --n-test 20000 --seed 0 \
      --out "$KOO/pools/yp165/vaishnav_ComplexDefined.npz"
  else
    # Task 2 tests the brief's premise that the two training sets share no sequence. A
    # 320k x 320k sample of them already shared 1,501 sequences, which at those sampling
    # rates implies millions, so the join is done exactly. If it comes back empty the
    # disjoint plan is unchanged and the vpair arms simply have no input file.
    .venv/bin/python "$KOO/bin/yp165_prep.py" vaishnav-paired \
      --root "$R" --n-train 300000 --n-test 50000 --seed 0 \
      --out "$KOO/pools/yp165/vaishnav_paired.npz"
  fi
fi
echo "yp165 prep $i done"
