#!/bin/bash
#SBATCH -p cpu-interactive
#SBATCH -t 02:00:00
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -J nlp_hl_Haiku5_5_medium_cpu_b
#SBATCH -o /path/to/heuristic-nlp/Haiku5_5_medium/logs/run_cpu_b-%j.out
export PYTHONPATH=/path/to/heuristic-nlp/.pydeps
export HL_OUT=/path/to/heuristic-nlp/Haiku5_5_medium/results_cpu_b
export HL_CACHE=/path/to/heuristic-nlp/Haiku5_5_medium/cache_cpu_b
cd /path/to/heuristic-nlp/Haiku5_5_medium
python3 run_all.py
