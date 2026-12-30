#!/bin/bash
set -e
export PYTHONPATH=/path/to/heuristic-nlp/.pydeps
PY=python3
ROOT=/path/to/heuristic-nlp/Hydrogen_medium
RES=$ROOT/results/iter3

run_if_missing() {
    local cat=$1
    local ds=$2
    local out="$RES/${cat}__${ds}.json"
    if [ -f "$out" ]; then
        echo "[SKIP] $out already exists"
    else
        echo "[RUN] iter3 $cat/$ds"
        $PY "$ROOT/$cat/iter3.py" --dataset "$ds"
    fi
}

for ds in ag_news imdb sst2; do
    run_if_missing text_classification "$ds"
done

for ds in conll2003 ud_ewt_pos wnut17; do
    run_if_missing sequence_labeling "$ds"
done

for ds in snli mrpc stsb; do
    run_if_missing sentence_pair "$ds"
done

for ds in squad_v1 squad_v2 adversarial_qa; do
    run_if_missing extractive_qa "$ds"
done

for ds in multi30k_en_de iwslt2017_en_de opus_books_en_fr; do
    run_if_missing machine_translation "$ds"
done

echo "[DONE] All iter3 datasets finished!"
