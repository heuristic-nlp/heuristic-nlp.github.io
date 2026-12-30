#!/usr/bin/env bash
# Run on a CPU allocation from this directory. Existing scores are immutable.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/deps:$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TMPDIR="$PWD/tmp" WORKERS=1
PY=python3
mkdir -p tmp logs results/iter{1,2,3}
for k in 1 2 3; do
    if [[ $k -gt 1 && ! -x machine_translation/decode$k ]]; then
        g++ -std=c++17 -O3 machine_translation/align$k.cpp -o machine_translation/decode$k
    fi
    "$PY" -u run.py "$k"
done
"$PY" summary.py
"$PY" verify.py
