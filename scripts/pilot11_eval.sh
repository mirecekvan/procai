#!/usr/bin/env bash
# Evaluate the #11 pilot: held-out loss of base / reasoning-pilot / control on BOTH
# frozen splits (same 12 fixed batches, seed 999), plus the 53-task check.
# Run after scripts/pilot11.sh has written ALLDONE to logs/pilot11_status.txt (local-only file;
# or just check checkpoints/pilot11_*.pt exist).
set -u
cd "$(dirname "$0")/.." || exit 1
OUT=logs/pilot11_results.txt
: > $OUT
if .venv/bin/python -c "import torch,sys;sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then DEV=cuda; else DEV=cpu; fi
for ck in procai_v3 pilot11_reasoning pilot11_control; do
  [ -f checkpoints/$ck.pt ] || { echo "$ck: checkpoints/$ck.pt not found, skipped" | tee -a $OUT; continue; }
  for split in train_v3full reasoning; do
    v=$(PYTHONPATH=src .venv/bin/python eval.py --ckpt checkpoints/$ck.pt --cache data/${split}_bpe_v3_12000 \
        --device $DEV --batches 12 --batch 16 --seqlen 1024 2>/dev/null | grep -oE 'VAL loss=[0-9.]+')
    echo "$ck on $split: $v" | tee -a $OUT
  done
  s=$(PYTHONPATH=src .venv/bin/python eval_reason.py --ckpt checkpoints/$ck.pt --device $DEV 2>/dev/null | grep -E '^(SCORE|STRICT|FIRST)' | tr '\n' ' ')
  echo "$ck 53-task: $s" | tee -a $OUT
done
echo EVALDONE >> $OUT
