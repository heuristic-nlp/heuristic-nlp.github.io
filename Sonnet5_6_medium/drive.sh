#!/bin/bash
# usage: drive.sh <iter> — all 15 datasets, on the compute node
ME=/path/to/heuristic-nlp/Sonnet5_6_medium
it=$1
bash $ME/run.sh text_classification $it sst2 ag_news imdb
bash $ME/run.sh sequence_labeling $it wnut17 conll2003 ud_ewt_pos
bash $ME/run.sh sentence_pair $it mrpc stsb snli
bash $ME/run.sh extractive_qa $it adversarial_qa squad_v1 squad_v2
bash $ME/run.sh machine_translation $it multi30k_en_de opus_books_en_fr iwslt2017_en_de
echo "DRIVE_DONE iter$it $(date +%T)"
