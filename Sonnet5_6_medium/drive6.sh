#!/bin/bash
ME=/path/to/heuristic-nlp/Sonnet5_6_medium
bash $ME/run.sh sentence_pair 3 snli
echo "DRIVE_DONE snli3 $(date +%T)"
