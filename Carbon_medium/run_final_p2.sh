#!/bin/bash
set -e
export PYTHONPATH=/path/to/heuristic-nlp/.pydeps
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
PY=python3
ROOT=/path/to/heuristic-nlp/Carbon_medium

echo "[$(date)] Starting Carbon_medium Final Worker on $(hostname) (CPUs=${SLURM_CPUS_PER_TASK:-8})"
$PY -u "$ROOT/sentence_pair/iter2.py"
$PY -u "$ROOT/sequence_labeling/iter3.py"
$PY -u "$ROOT/sentence_pair/iter3.py"

C1=$(ls -1 "$ROOT/results/iter1"/*.json 2>/dev/null | wc -l)
C2=$(ls -1 "$ROOT/results/iter2"/*.json 2>/dev/null | wc -l)
C3=$(ls -1 "$ROOT/results/iter3"/*.json 2>/dev/null | wc -l)
echo "[$(date)] Counts: iter1=$C1 iter2=$C2 iter3=$C3"
if [ "$C1" -eq 15 ] && [ "$C2" -eq 15 ] && [ "$C3" -eq 15 ]; then
  $PY -u "$ROOT/build_summary.py"
fi
