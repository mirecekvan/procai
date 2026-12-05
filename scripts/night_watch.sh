#!/usr/bin/env bash
# Every 1000 steps: score the 53 tasks on the latest night checkpoint (not logged to the
# tracked history), keep a copy every 2000 steps. Output: logs/night_eval.txt
# Run alongside scripts/overnight.sh (reads logs/night_train.log + logs/night_status.txt).
cd "$(dirname "$0")/.." || exit 1
OUT=logs/night_eval.txt
last=0
while ! grep -q 'TRAIN exit' logs/night_status.txt 2>/dev/null; do
  n=$(grep -c '^  saved' logs/night_train.log 2>/dev/null || true); n=${n:-0}
  if [ "$n" -ge $((last + 2)) ] && [ -f checkpoints/procai_v3_night.pt ]; then
    last=$n
    DEV=cuda; .venv/bin/python -c "import torch,sys;sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null || DEV=cpu
    r=$(PYTHONPATH=src .venv/bin/python eval_reason.py --ckpt checkpoints/procai_v3_night.pt \
        --tok_path checkpoints/bpe_v3_12000_digits.json --device $DEV --no_log 2>/dev/null \
        | grep -E '^(ckpt step|SCORE|STRICT|FIRST)' | sed -E 's/ cfg=.*//' | tr '\n' ' ')
    echo "$(date +%H:%M) $r" >> $OUT
    [ $((n % 4)) -eq 0 ] && cp checkpoints/procai_v3_night.pt checkpoints/night_snap_$n.pt
  fi
  sleep 60
done
