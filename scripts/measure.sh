#!/usr/bin/env bash
# measure.sh CKPT LABEL [TOK] - the full report for one checkpoint -> logs/results_LABEL.txt
#   53 tasks (substring / word-boundary / FIRST), held-out arithmetic by tier, held-out loss on the
#   digit-tokenized replay split (forgetting check; base v3 reads 2.11 on the original split)
set -u
cd "$(dirname "$0")/.." || exit 1
CK=$1; LABEL=$2; TOK=${3:-checkpoints/bpe_v3_12000_digits.json}
OUT=logs/results_$LABEL.txt
{
  echo "== $LABEL  ($CK, tokenizer $TOK)  $(date '+%F %H:%M')"
  echo "-- 53 tasks"
  PYTHONPATH=src .venv/bin/python eval_reason.py --ckpt $CK --tok_path $TOK --device cuda 2>/dev/null \
    | grep -E '^(ckpt step|SCORE|STRICT|FIRST)' | sed -E 's/ cfg=.*//'
  echo "-- held-out arithmetic (40 per tier)"
  PYTHONPATH=src .venv/bin/python scripts/eval_arith.py --ckpt $CK --tok_path $TOK --show 0 2>/dev/null | grep -E '^[a-z0-9]+ +[0-9]+/|HELD-OUT'
  echo "-- held-out loss, digit-tokenized replay split"
  PYTHONPATH=src .venv/bin/python eval.py --ckpt $CK --tok_path $TOK --cache data/replay_digits_v3 \
    --device cuda --batches 12 --batch 16 --seqlen 1024 2>/dev/null | grep -E 'VAL loss'
} > $OUT 2>&1
cat $OUT
