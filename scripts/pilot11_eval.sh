#!/usr/bin/env bash
# Evaluate the #11 pilot: held-out loss of base / reasoning-pilot / control on BOTH
# frozen splits (same 12 fixed batches, seed 999), plus the 53-task check.
# Run after scripts/pilot11.sh has written ALLDONE to logs/pilot11_status.txt.
set -u
cd "$(dirname "$0")/.." || exit 1
OUT=logs/pilot11_results.txt
: > $OUT
for ck in procai_v3 pilot11_reasoning pilot11_control; do
  for split in train_v3full reasoning; do
    v=$(PYTHONPATH=src .venv/bin/python eval.py --ckpt checkpoints/$ck.pt --cache data/${split}_bpe_v3_12000 \
        --device cuda --batches 12 --batch 16 --seqlen 1024 2>/dev/null | grep -oE 'VAL loss=[0-9.]+')
    echo "$ck on $split: $v" | tee -a $OUT
  done
  s=$(PYTHONPATH=src .venv/bin/python eval_reason.py --ckpt checkpoints/$ck.pt --device cuda 2>/dev/null | grep -E '^(SCORE|STRICT)' | tr '\n' ' ')
  echo "$ck 53-task: $s" | tee -a $OUT
done
echo EVALDONE >> $OUT
