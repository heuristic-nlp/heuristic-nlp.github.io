#!/bin/bash
set -e
export PYTHONPATH=/path/to/heuristic-nlp/.pydeps
PY=python3
ROOT=/path/to/heuristic-nlp/Hydrogen_medium
RES=$ROOT/results/iter2

run_if_missing() {
    local cat=$1
    local ds=$2
    local out="$RES/${cat}__${ds}.json"
    if [ -f "$out" ]; then
        echo "[SKIP] $out already exists"
    else
        echo "[RUN] iter2 $cat/$ds"
        $PY "$ROOT/$cat/iter2.py" --dataset "$ds"
    fi
}

for ds in conll2003 ud_ewt_pos wnut17; do
    run_if_missing sequence_labeling "$ds"
done

for ds in snli mrpc stsb; do
    run_if_missing sentence_pair "$ds"
done

for ds in squad_v1 squad_v2 adversarial_qa; do
    run_if_missing extractive_qa "$ds"
done

echo "[DONE] All iter2 remaining datasets finished!"
