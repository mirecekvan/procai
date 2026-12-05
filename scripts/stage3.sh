#!/usr/bin/env bash
# Stage 3: answer-only loss. Continues checkpoints/procai_v3_stage2.pt -> procai_v3_stage3.pt (stage2 is never edited).
#   80% of rows: synthetic tasks (data/synth_v3, carry-balanced arithmetic profile) whose QUESTION tokens carry no loss;
#   20% of rows: replay of the original corpus (digit-split) to keep language skills.
set -u
cd "$(dirname "$0")/.." || exit 1
STEPS=${STAGE3_STEPS:-134500}   # 5000 steps after stage 2's 129500
[ -f checkpoints/procai_v3_stage2.pt ] || { echo "run scripts/stage2.sh first"; exit 1; }
[ -f data/replay_digits_v3_train.npy ] || { echo "run scripts/overnight.sh first (replay cache)"; exit 1; }
[ -f data/synth_v3_train.npy ] || { .venv/bin/python scripts/make_synth.py --profile arith --balance --seed 2 --n 2400000 --out data/synth_v3.jsonl \
    && .venv/bin/python scripts/build_synth_masked.py data/synth_v3.jsonl data/synth_v3; }
[ -f checkpoints/procai_v3_stage3.pt ] || cp checkpoints/procai_v3_stage2.pt checkpoints/procai_v3_stage3.pt
.venv/bin/python train_torch.py \
  --cache_prefix data/replay_digits_v3 --mix_prefix data/synth_v3 --mix_frac 0.8 \
  --tok_path checkpoints/bpe_v3_12000_digits.json \
  --d 640 --layers 16 --tie --hybrid --attn_at 5,11 --heads 8 --window 512 \
  --ckpt checkpoints/procai_v3_stage3.pt --steps $STEPS --sched_from 129500 --rewarm 100 \
  --seqlen 1024 --batch 16 --accum 2 --ce_chunks 4 --ckpt_blocks --loss_ignore_first 16 \
  --schedule wsd --decay_frac 0.3 --optim muon --muon_lr 0.006 --lr 2e-4 \
  --save_every 500 --val_every 500 --val_batches 12 --threads 4 --compile --resume \
  >> logs/stage3_train.log 2>&1
echo "STAGE3 exit=$?" >> logs/chain_status.txt
