#!/bin/bash
#SBATCH -p secondary
#SBATCH --gres=gpu:1
#SBATCH -t 01:00:00
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -J nlp_hl_smoke_gpu
#SBATCH -o /path/to/heuristic-nlp/Haiku5_5_medium/logs/smoke_gpu-%j.out
export PYTHONPATH=/path/to/heuristic-nlp/.pydeps
export HL_LIMIT=300
export HL_OUT=/path/to/heuristic-nlp/Haiku5_5_medium/smoke_gpu
export HL_CACHE=/path/to/heuristic-nlp/Haiku5_5_medium/smoke_gpu_cache
cd /path/to/heuristic-nlp/Haiku5_5_medium
time python3 run_all.py
