#!/bin/bash
#SBATCH --job-name=ox191_cache
#SBATCH --partition=cpuq
#SBATCH --qos=cpu_snice
#SBATCH --cpus-per-task=4 --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/grid/wsbs/home_norepl/christen/ALBench-S2F/outputs/oracle_v3_sknsh/slurm_cache_%j.log
R=/grid/wsbs/home_norepl/christen/ALBench-S2F
cd $R
set +u; source /etc/profile.d/modules.sh; [ -f ~/.bash_profile ] && source ~/.bash_profile || true; set -u
source .venv/bin/activate
export PYTHONPATH="$PWD:$PWD/experiments" PYTHONUNBUFFERED=1 TQDM_DISABLE=1
python scripts/analysis/ox191_build_sknsh_oracle_cache_dec22.py \
  --repo $R \
  --table /grid/koo/home/christen/gosai_raw/DATA-Table_S2__MPRA_dataset.txt \
  --ol46-sknsh /grid/wsbs/home_norepl/christen/ALBench-S2F_noveltest/data/zenodo_10698014/MPRA_Datasets/Validation/OL46_SKNSH_20220720.out \
  --poolmap $R/data/k562/oracle_poolmap_v2.npy \
  --out-dir $R/outputs/oracle_v3_sknsh/cache
