#!/usr/bin/env bash
# Stage 4: balanced answer-only. Continues checkpoints/procai_v3_stage3.pt -> procai_v3_stage4.pt (stage3 is never edited).
#   70% synthetic rows from data/synth_v4 (profile "mixed": arithmetic + sentence completion + sequences + recall,
#   question tokens carry no loss); 30% replay of the original corpus (digit-split) against forgetting.
set -u
cd "$(dirname "$0")/.." || exit 1
STEPS=${STAGE4_STEPS:-138000}   # 3500 steps after stage 3's 134500
[ -f checkpoints/procai_v3_stage3.pt ] || { echo "run scripts/stage3.sh first"; exit 1; }
[ -f data/replay_digits_v3_train.npy ] || { echo "run scripts/overnight.sh first (replay cache)"; exit 1; }
[ -f data/synth_v4_train.npy ] || { .venv/bin/python scripts/make_synth.py --profile mixed --balance --seed 3 --n 2400000 --out data/synth_v4.jsonl \
    && .venv/bin/python scripts/build_synth_masked.py data/synth_v4.jsonl data/synth_v4; }
[ -f checkpoints/procai_v3_stage4.pt ] || cp checkpoints/procai_v3_stage3.pt checkpoints/procai_v3_stage4.pt
.venv/bin/python train_torch.py \
  --cache_prefix data/replay_digits_v3 --mix_prefix data/synth_v4 --mix_frac 0.7 \
  --tok_path checkpoints/bpe_v3_12000_digits.json \
  --d 640 --layers 16 --tie --hybrid --attn_at 5,11 --heads 8 --window 512 \
  --ckpt checkpoints/procai_v3_stage4.pt --steps $STEPS --sched_from 134500 --rewarm 100 \
  --seqlen 1024 --batch 16 --accum 2 --ce_chunks 4 --ckpt_blocks --loss_ignore_first 16 \
  --schedule wsd --decay_frac 0.4 --optim muon --muon_lr 0.004 --lr 1.5e-4 \
  --save_every 500 --val_every 500 --val_batches 12 --threads 4 --compile --resume \
  >> logs/stage4_train.log 2>&1
echo "STAGE4 exit=$?" >> logs/chain_status.txt
