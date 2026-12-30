#!/bin/bash
set -e

export PYTHONPATH=/path/to/heuristic-nlp/.pydeps
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}

PY=python3
ROOT=/path/to/heuristic-nlp/Carbon_medium
mkdir -p "$ROOT/logs" "$ROOT/results/iter3"

echo "[$(date)] Starting Carbon_medium Iteration 3 on $(hostname) (CPUs=${SLURM_CPUS_PER_TASK:-8})"

$PY -u "$ROOT/text_classification/iter3.py"
$PY -u "$ROOT/sequence_labeling/iter3.py"
$PY -u "$ROOT/sentence_pair/iter3.py"
$PY -u "$ROOT/extractive_qa/iter3.py"
$PY -u "$ROOT/machine_translation/iter3.py"

echo "[$(date)] Finished Carbon_medium Iteration 3. Result count: $(ls -1 $ROOT/results/iter3/*.json 2>/dev/null | wc -l)"
$PY -u "$ROOT/build_summary.py"
