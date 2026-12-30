#!/bin/bash
ME=/path/to/heuristic-nlp/Sonnet5_6_medium
until grep -q 'DRIVE_DONE iter2' $ME/logs/drive_iter2.log; do sleep 15; done
bash $ME/run.sh extractive_qa 2 adversarial_qa squad_v1 squad_v2
echo "DRIVE_DONE qa2 $(date +%T)"
