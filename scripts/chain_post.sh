#!/usr/bin/env bash
# after the night run: measure it, run stage 2 (numbers-heavy), measure that. Sequential, one GPU job at a time.
cd "$(dirname "$0")/.." || exit 1
until grep -q 'overnight done' logs/chain_status.txt; do sleep 30; done
scripts/measure.sh checkpoints/procai_v3_night.pt night > /dev/null;  echo "measured night $(date +%T)" >> logs/chain_status.txt
scripts/stage2.sh;                                                    echo "stage2 done $(date +%T)" >> logs/chain_status.txt
scripts/measure.sh checkpoints/procai_v3_stage2.pt stage2 > /dev/null; echo "measured stage2 $(date +%T)" >> logs/chain_status.txt
