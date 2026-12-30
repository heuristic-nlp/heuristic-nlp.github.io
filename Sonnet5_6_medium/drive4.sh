#!/bin/bash
ME=/path/to/heuristic-nlp/Sonnet5_6_medium
bash $ME/run.sh machine_translation 3 multi30k_en_de opus_books_en_fr iwslt2017_en_de
bash $ME/run.sh extractive_qa 3 adversarial_qa squad_v1 squad_v2
echo "DRIVE_DONE iter3b $(date +%T)"
