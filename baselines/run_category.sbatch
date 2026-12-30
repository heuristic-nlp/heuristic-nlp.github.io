#!/bin/bash
#SBATCH --account=default_account
#SBATCH --partition=secondary
#SBATCH --gres=gpu:H100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/path/to/heuristic-nlp/baselines/logs/%x_%j.out
#SBATCH --error=/path/to/heuristic-nlp/baselines/logs/%x_%j.err

set -euo pipefail
export HF_HOME="/path/to/workspace/cache/huggingface"
export PYTHONPATH="/path/to/heuristic-nlp/.pydeps:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false

echo "Host: $(hostname) | GPU:"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

python3 -u \
  /path/to/heuristic-nlp/baselines/run_nn_baseline.py \
  --category "$1"
