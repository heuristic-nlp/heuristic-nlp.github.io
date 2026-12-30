#!/bin/bash
ME=/path/to/heuristic-nlp/Sonnet5_6_medium
bash $ME/run.sh sequence_labeling 3 wnut17 conll2003 ud_ewt_pos
bash $ME/run.sh sentence_pair 3 mrpc stsb
bash $ME/run.sh text_classification 3 sst2 imdb ag_news
bash $ME/run.sh sentence_pair 3 snli
echo "DRIVE_DONE iter3a $(date +%T)"
