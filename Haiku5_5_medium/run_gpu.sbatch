#!/bin/bash
#SBATCH -p secondary
#SBATCH --gres=gpu:1
#SBATCH -t 03:55:00
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -J nlp_hl_Haiku5_5_medium_gpu
#SBATCH -o /path/to/heuristic-nlp/Haiku5_5_medium/logs/run_gpu-%j.out
export PYTHONPATH=/path/to/heuristic-nlp/.pydeps
cd /path/to/heuristic-nlp/Haiku5_5_medium
python3 run_all.py
