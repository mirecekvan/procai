#!/usr/bin/env bash
# measure.sh CKPT LABEL [TOK] - the full report for one checkpoint -> logs/results_LABEL.txt
#   53 tasks (substring / word-boundary / FIRST), held-out arithmetic by tier, held-out loss on the
#   digit-tokenized replay split (v3.1 reads 2.127 here, 2.283 digit-free via eval_numberless; base v3 read 2.111 on the original split)
set -u
cd "$(dirname "$0")/.." || exit 1
CK=$1; LABEL=$2
if [ -n "${3:-}" ]; then TOK=$3
elif [[ $CK == *night* || $CK == *stage* || $CK == *v3_1* ]]; then TOK=checkpoints/bpe_v3_12000_digits.json
else TOK=checkpoints/bpe_v3_12000.json; fi
[ -f "$CK" ] || { echo "checkpoint not found: $CK"; exit 1; }
if .venv/bin/python -c "import torch,sys;sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then DEV=cuda; else DEV=cpu; fi
OUT=logs/results_$LABEL.txt
{
  echo "== $LABEL  ($CK, tokenizer $TOK)  $(date '+%F %H:%M')"
  echo "-- 53 tasks"
  PYTHONPATH=src .venv/bin/python eval_reason.py --ckpt $CK --tok_path $TOK --device $DEV 2>/dev/null \
    | grep -E '^(ckpt step|SCORE|STRICT|FIRST)' | sed -E 's/ cfg=.*//'
  echo "-- held-out arithmetic (40 per tier)"
  PYTHONPATH=src .venv/bin/python scripts/eval_arith.py --ckpt $CK --tok_path $TOK --show 0 2>/dev/null | grep -E '^[a-z0-9]+ +[0-9]+/|HELD-OUT'
  echo "-- held-out loss, digit-tokenized replay split"
  PYTHONPATH=src .venv/bin/python eval.py --ckpt $CK --tok_path $TOK --cache data/replay_digits_v3 \
    --device $DEV --batches 12 --batch 16 --seqlen 1024 2>/dev/null | grep -E 'VAL loss'
} > $OUT 2>&1
cat $OUT
