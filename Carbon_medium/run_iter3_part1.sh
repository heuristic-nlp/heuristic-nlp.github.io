#!/bin/bash
set -e
export PYTHONPATH=/path/to/heuristic-nlp/.pydeps
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
PY=python3
ROOT=/path/to/heuristic-nlp/Carbon_medium
mkdir -p "$ROOT/results/iter3" "$ROOT/logs"

echo "[$(date)] Starting Carbon_medium Iter 3 Part 1 (TC + QA + MT) on $(hostname) (CPUs=${SLURM_CPUS_PER_TASK:-8})"
$PY -u "$ROOT/text_classification/iter3.py"
$PY -u "$ROOT/extractive_qa/iter3.py"
$PY -u "$ROOT/machine_translation/iter3.py"
echo "[$(date)] Finished Carbon_medium Iter 3 Part 1"
