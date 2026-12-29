#!/bin/bash
# Verify tonight's two launches from the runs' OWN artefacts: the y230 wave-3 yeast cells and
# the EvoLoop K562 arm4 designs.
#
# THIS IS A BATCH JOB AND NOT AN `ssh python`, deliberately. Reading ~300 small JSON files is
# cheap, but the rule here is not about cost -- a login-node violation cost penalty3 on Dec 21
# (an enet_loop at 4,774% CPU and a 3-day `find /`), and "it was only a little analysis" is the
# argument that produced it. Every analysis is sbatched. cpuq_base because this needs no GPU
# and a GPU QoS would spend one of the eight job slots the arm4 designs are using.
#SBATCH --job-name=v240
#SBATCH --partition=cpuq
#SBATCH --qos=cpuq_base
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
# Set in the same breath as the QoS. cpuq_base's MaxWall is 2 days; 20 minutes clears it.
#SBATCH --time=00:20:00
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/v240_%j.log
set -uo pipefail
K=/grid/koo/home/christen/nov25_extra
REPO=/grid/wsbs/home_norepl/christen/ALBench-S2F
PY="$REPO/.venv/bin/python"

echo "############ y230 wave 3: are the new cells poolable with the 18 that exist? ############"
# Exit code is NOT ignored: this script's whole job is to fail loudly. A verification that
# reports a problem and exits 0 is the rc=0 lie this project keeps being bitten by.
"$PY" -u "$K/y230/y230_verify_wave3.py" "$K/outputs/y230"
y_rc=$?
echo "### y230 verify rc=$y_rc"

echo
echo "############ EvoLoop arm4: stamps, proposer, and the GPU class each design drew ########"
"$PY" -u "$K/evo_k562_arm4/verify_arm4.py"
e_rc=$?
echo "### arm4 verify rc=$e_rc"

echo
echo "############ GPU-hours actually spent by tonight's three submissions ####################"
# Measured, not projected. The budget for the night is ~200 GPU-h and the projection was ~101;
# this is how that projection gets checked rather than repeated.
export PATH=/cm/shared/apps/slurm/current/bin:$PATH
sacct -X --starttime=2026-12-29 --format=JobID%16,JobName%12,State%12,Elapsed,AllocTRES%42 -P \
  | grep -E "y230c|evo_R|JobID" || echo "(no completed jobs yet)"

echo
if [ $y_rc -ne 0 ] || [ $e_rc -ne 0 ]; then
  echo "v240: AT LEAST ONE VERIFICATION FAILED (y230=$y_rc arm4=$e_rc)"
  exit 1
fi
echo "v240: both verifications passed"
exit 0
