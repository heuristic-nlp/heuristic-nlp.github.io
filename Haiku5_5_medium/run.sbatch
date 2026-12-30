#!/bin/bash
#SBATCH -p cpu-interactive
#SBATCH -t 02:00:00
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -J nlp_hl_Haiku5_5_medium
#SBATCH -o /path/to/heuristic-nlp/Haiku5_5_medium/logs/slurm-%j.out

export PYTHONPATH=/path/to/heuristic-nlp/.pydeps
PY=python3
cd /path/to/heuristic-nlp/Haiku5_5_medium || exit 1
$PY run_all.py
