#!/usr/bin/env bash
# Stage 2 (after scripts/overnight.sh): the same model, numbers-heavy. Continues
# checkpoints/procai_v3_night.pt -> checkpoints/procai_v3_stage2.pt (the night ckpt is copied, never edited).
#   data: 60% synthetic tasks, profile "arith" (52% arithmetic, carry-balanced, + multi-step), 40% replay
#   held-out arithmetic (the hash slice) stays held out; the 53 eval tasks stay out (make_synth guards both)
set -u
cd "$(dirname "$0")/.." || exit 1
STEPS=${STAGE2_STEPS:-129500}   # 3000 steps after the night run's 126500
[ -f checkpoints/procai_v3_night.pt ] || { echo "run scripts/overnight.sh first"; exit 1; }
[ -f data/replay_digits_v3_train.npy ] || { echo "run scripts/overnight.sh first (replay cache)"; exit 1; }
.venv/bin/python scripts/build_synth2.py >> logs/stage2_build.log 2>&1 || { echo 'STAGE2 BUILD FAILED' >> logs/chain_status.txt; exit 1; }
[ -f checkpoints/procai_v3_stage2.pt ] || cp checkpoints/procai_v3_night.pt checkpoints/procai_v3_stage2.pt
.venv/bin/python train_torch.py \
  --cache_prefix data/replay_digits_v3 --mix_prefix data/synth_v2 --mix_frac 0.6 \
  --tok_path checkpoints/bpe_v3_12000_digits.json \
  --d 640 --layers 16 --tie --hybrid --attn_at 5,11 --heads 8 --window 512 \
  --ckpt checkpoints/procai_v3_stage2.pt --steps $STEPS --sched_from 126500 --rewarm 100 \
  --seqlen 1024 --batch 16 --accum 2 --ce_chunks 4 --ckpt_blocks --loss_ignore_first 16 \
  --schedule wsd --decay_frac 0.3 --optim muon --muon_lr 0.008 --lr 2.5e-4 \
  --save_every 500 --val_every 500 --val_batches 12 --threads 4 --compile --resume \
  >> logs/stage2_train.log 2>&1
echo "STAGE2 exit=$?" >> logs/chain_status.txt
