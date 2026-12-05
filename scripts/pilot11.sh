#!/usr/bin/env bash
# docs/ideas.md #11 pilot: continue v3 for 2000 steps (120000 -> 122000) on
# (A) the reasoning mix vs (B) the original v3full corpus. Same schedule, half LR.
# Resumable: each run continues from its own checkpoints/pilot11_<run>.pt.
set -u
cd "$(dirname "$0")/.." || exit 1
COMMON="--tok_path checkpoints/bpe_v3_12000.json --d 640 --layers 16 --tie --hybrid --attn_at 5,11 --heads 8 --window 512
 --seqlen 1024 --batch 16 --accum 2 --ce_chunks 4 --ckpt_blocks --loss_ignore_first 16 --schedule wsd --decay_frac 0.1
 --optim muon --warmup 500 --save_every 500 --val_every 500 --val_batches 12 --threads ${PILOT_THREADS:-4} --compile --resume
 --steps 150000 --stop_at 122000 --muon_lr 0.01 --lr 3e-4"
for run in reasoning control; do
  if [ $run = reasoning ]; then PFX=data/reasoning_bpe_v3_12000; else PFX=data/train_v3full_bpe_v3_12000; fi
  CK=checkpoints/pilot11_$run.pt
  [ -f ${PFX}_train.npy ] || { echo "need local $PFX split (git-ignored .npy)"; exit 1; }
  [ -f $CK ] || { [ -f checkpoints/procai_v3.pt ] \
    || { echo "need checkpoints/procai_v3.pt (local training checkpoint)"; exit 1; }; \
    cp checkpoints/procai_v3.pt $CK; }
  .venv/bin/python train_torch.py $COMMON --cache_prefix $PFX --ckpt $CK >> logs/pilot11_$run.log 2>&1
  echo "TRAIN $run exit=$?" >> logs/pilot11_status.txt
done
echo ALLDONE >> logs/pilot11_status.txt
