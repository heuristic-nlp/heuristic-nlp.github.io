#!/bin/bash
# usage: run.sh <category> <iter> [datasets...]   (run on the compute node)
export PYTHONPATH=/path/to/heuristic-nlp/.pydeps PYTHONHASHSEED=0 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
ME=/path/to/heuristic-nlp/Sonnet5_6_medium
cat=$1; it=$2; shift 2
mkdir -p $ME/logs; cd $ME/$cat
for ds in "${@}"; do
  echo "=== $cat iter$it $ds $(hostname) $(date +%T)"
  python3 iter$it.py $ds 2>&1 | tee $ME/logs/${cat}_iter${it}_${ds}.log
done
