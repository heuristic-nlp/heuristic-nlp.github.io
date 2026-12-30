#!/bin/bash
set -e
export PYTHONPATH=/path/to/heuristic-nlp/.pydeps
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
PY=python3
ROOT=/path/to/heuristic-nlp/Carbon_medium
echo "[$(date)] Starting SP Iter 3 on $(hostname)"
$PY -u "$ROOT/sentence_pair/iter3.py"
C3=$(ls -1 "$ROOT/results/iter3"/*.json 2>/dev/null | wc -l)
if [ "$C3" -eq 15 ]; then $PY -u "$ROOT/build_summary.py"; fi
