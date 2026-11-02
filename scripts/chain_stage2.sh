#!/usr/bin/env bash
# stage 2 (numbers-heavy) then the full measurement of its checkpoint.
cd "$(dirname "$0")/.." || exit 1
scripts/stage2.sh
scripts/measure.sh checkpoints/procai_v3_stage2.pt stage2 > /dev/null; echo "measured stage2 $(date +%T)" >> logs/chain_status.txt
