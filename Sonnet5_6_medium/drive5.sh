#!/bin/bash
ME=/path/to/heuristic-nlp/Sonnet5_6_medium
bash $ME/run.sh extractive_qa 3 adversarial_qa squad_v1 squad_v2
echo "DRIVE_DONE qa3 $(date +%T)"
