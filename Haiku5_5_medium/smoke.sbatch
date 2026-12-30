#!/bin/bash
#SBATCH -p cpu-interactive
#SBATCH -t 00:40:00
#SBATCH -c 2
#SBATCH --mem=16G
#SBATCH -J nlp_hl_smoke
#SBATCH -o /path/to/heuristic-nlp/Haiku5_5_medium/logs/smoke-%j.out
export PYTHONPATH=/path/to/heuristic-nlp/.pydeps
export HL_LIMIT=300
export HL_OUT=/path/to/heuristic-nlp/Haiku5_5_medium/smoke
export HL_CACHE=/path/to/heuristic-nlp/Haiku5_5_medium/smoke_cache
cd /path/to/heuristic-nlp/Haiku5_5_medium
time python3 run_all.py
