#!/usr/bin/env bash
# Overnight run: continue v3 (step 120000) on 70% replay of the original corpus + 30% synthetic
# tasks (scripts/make_synth.py), with numbers split into single digits (scripts/make_digit_tokenizer.py).
# Writes checkpoints/procai_v3_night.pt (procai_v3.pt is never touched). Resumable: rerun to continue.
set -u
cd "$(dirname "$0")/.." || exit 1
STEPS=${NIGHT_STEPS:-126500}
[ -f checkpoints/bpe_v3_12000_digits.json ] || .venv/bin/python scripts/make_digit_tokenizer.py
[ -f data/synth_v1.jsonl ] || .venv/bin/python scripts/make_synth.py --n 2400000 --out data/synth_v1.jsonl
# needs local data/mix_v2.jsonl (9.6 GB, git-ignored) + data/synth_v1.jsonl (make_synth.py)
.venv/bin/python scripts/build_replay.py >> logs/night_build.log 2>&1 || { echo "BUILD FAILED" >> logs/night_status.txt; exit 1; }
# the #11 pilot evaluation (scripts/pilot11_eval.sh) also needs the GPU: wait for it if it is running
while pgrep -f 'pilot11_eval|scripts/pilot11.sh' >/dev/null; do sleep 20; done
[ -f checkpoints/procai_v3_night.pt ] || { [ -f checkpoints/procai_v3.pt ] \
  || { echo "need checkpoints/procai_v3.pt (local training checkpoint)"; exit 1; }; \
  cp checkpoints/procai_v3.pt checkpoints/procai_v3_night.pt; }
.venv/bin/python train_torch.py \
  --cache_prefix data/replay_digits_v3 --mix_prefix data/synth_v1 --mix_frac 0.3 \
  --tok_path checkpoints/bpe_v3_12000_digits.json \
  --d 640 --layers 16 --tie --hybrid --attn_at 5,11 --heads 8 --window 512 \
  --ckpt checkpoints/procai_v3_night.pt --steps $STEPS --sched_from 120000 --rewarm 200 \
  --seqlen 1024 --batch 16 --accum 2 --ce_chunks 4 --ckpt_blocks --loss_ignore_first 16 \
  --schedule wsd --decay_frac 0.2 --optim muon --muon_lr 0.01 --lr 3e-4 \
  --save_every 500 --val_every 500 --val_batches 12 --threads 4 --compile --resume \
  >> logs/night_train.log 2>&1
echo "TRAIN exit=$?" >> logs/night_status.txt
