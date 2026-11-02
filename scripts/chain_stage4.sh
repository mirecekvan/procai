#!/usr/bin/env bash
cd "$(dirname "$0")/.." || exit 1
scripts/stage4.sh
scripts/measure.sh checkpoints/procai_v3_stage4.pt stage4 > /dev/null; echo "measured stage4 $(date +%T)" >> logs/chain_status.txt
