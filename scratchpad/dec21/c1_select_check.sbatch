#!/bin/bash
#SBATCH --job-name=c1_sel
#SBATCH --qos=cpu_snice
#SBATCH --partition=cpuq
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/c1_sel_%j.log
cd /grid/wsbs/home_norepl/christen/ALBench-S2F
.venv/bin/python -u /grid/koo/home/christen/nov25_extra/bin/c1_select_check.py
