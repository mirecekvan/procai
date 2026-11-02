#!/usr/bin/env bash
cd "$(dirname "$0")/.." || exit 1
scripts/stage3.sh
scripts/measure.sh checkpoints/procai_v3_stage3.pt stage3 > /dev/null; echo "measured stage3 $(date +%T)" >> logs/chain_status.txt
