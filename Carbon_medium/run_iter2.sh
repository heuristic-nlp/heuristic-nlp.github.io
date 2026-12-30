#!/bin/bash
set -e

export PYTHONPATH=/path/to/heuristic-nlp/.pydeps
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}

PY=python3
ROOT=/path/to/heuristic-nlp/Carbon_medium
mkdir -p "$ROOT/logs"

echo "[$(date)] Starting Carbon_medium Iteration 2 on $(hostname) (CPUs=${SLURM_CPUS_PER_TASK:-16})"

$PY -u "$ROOT/text_classification/iter2.py"
$PY -u "$ROOT/sequence_labeling/iter2.py"
$PY -u "$ROOT/sentence_pair/iter2.py"
$PY -u "$ROOT/extractive_qa/iter2.py"
$PY -u "$ROOT/machine_translation/iter2.py"

echo "[$(date)] Finished Carbon_medium Iteration 2. Result count: $(ls -1 $ROOT/results/iter2/*.json 2>/dev/null | wc -l)"
