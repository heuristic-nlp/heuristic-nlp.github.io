#!/bin/bash
set -e
export PYTHONPATH=/path/to/heuristic-nlp/.pydeps
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
PY=python3
ROOT=/path/to/heuristic-nlp/Carbon_medium
echo "[$(date)] Starting Carbon_medium Iter 2 QA worker on $(hostname)"
$PY -u "$ROOT/extractive_qa/iter2.py"
echo "[$(date)] Finished Carbon_medium Iter 2 QA worker"
