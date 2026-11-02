#!/usr/bin/env bash
# 1. finish the #11 pilot (control run resumes), 2. evaluate it, 3. the overnight run
# (digit tokenizer + synthetic tasks + replay). Strictly sequential: one job on the GPU at a time.
cd "$(dirname "$0")/.." || exit 1
echo "CHAIN start $(date +%F\ %T)" >> logs/chain_status.txt
scripts/pilot11.sh;      echo "pilot11 done $(date +%T)" >> logs/chain_status.txt
scripts/pilot11_eval.sh; echo "pilot11 eval done $(date +%T)" >> logs/chain_status.txt
rm -f logs/night_status.txt
scripts/night_watch.sh &
BUILD_WORKERS=6 scripts/overnight.sh; echo "overnight done $(date +%T)" >> logs/chain_status.txt
wait
