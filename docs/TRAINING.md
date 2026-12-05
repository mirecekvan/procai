# Training, data, evaluation

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt        # + boto3 by hand for the SWH code fetcher
```

`eval.py` and `eval_reason.py` import `procai`, so they need `PYTHONPATH=src` (as in the
commands below).

## Train

The v3 run as launched (systemd unit `procai-train.service`):

```bash
.venv/bin/python train_torch.py \
  --cache_prefix data/train_v3full_bpe_v3_12000 --tok_path checkpoints/bpe_v3_12000.json \
  --d 640 --layers 16 --tie --hybrid --attn_at 5,11 --heads 8 --window 512 \
  --ckpt checkpoints/procai_v3.pt --steps 120000 \
  --seqlen 1024 --batch 16 --accum 2 --ce_chunks 4 --ckpt_blocks --loss_ignore_first 16 \
  --schedule wsd --decay_frac 0.1 --optim muon --warmup 500 \
  --save_every 250 --val_every 1000 --val_batches 12 --threads 8 --compile --resume
```

Notes from the v3 run itself:

* `--resume` is the normal way to start. It keeps the RNG stream, the step
  counter and the schedule position; optimizer state is validated on load and
  falls back to a fresh optimizer if the saved state is corrupt. The v3 log
  contains 41 resumes and 16 fresh-optimizer recoveries.
* `--ckpt_blocks` (activation checkpointing) and `--accum` are the OOM guards
  that make 93M + seqlen 1024 fit in 8GB VRAM / 16GB RAM.
* `--compile` is worth ~1.5x step time. The `compiled in 4s` line in the log
  is a warm inductor cache; a cold compile takes minutes.
* A fresh corpus/tokenizer means a fresh lineage: pick a new `--cache_prefix`,
  `--tok_path` and `--ckpt`, never `--resume` across a vocab change.

## Continuation (v3 -> v3.1)

Four stages from `procai_v3.pt` (step 120000), all with `--d 640 --layers 16 --tie --hybrid
--attn_at 5,11 --heads 8 --window 512 --seqlen 1024 --batch 16 --accum 2 --ce_chunks 4
--ckpt_blocks --loss_ignore_first 16 --optim muon` and the digit tokenizer
(`--tok_path checkpoints/bpe_v3_12000_digits.json`):

| stage | script | steps | data | LR (muon / adam) |
|---|---|---|---|---|
| night | `scripts/overnight.sh` | 120000 -> 126500 | 70% replay + 30% synth_v1 | 0.01 / 3e-4 |
| 2 | `scripts/stage2.sh` | 126500 -> 129500 | 40% replay + 60% synth_v2 (arith) | 0.008 / 2.5e-4 |
| 3 | `scripts/stage3.sh` | 129500 -> 134500 | 20% replay + 80% synth_v3, answer-only | 0.006 / 2e-4 |
| 4 | `scripts/stage4.sh` | 134500 -> 138000 | 30% replay + 70% synth_v4 (mixed), answer-only | 0.004 / 1.5e-4 |

Each stage resumes the previous checkpoint (`--resume`, `--sched_from <prev-step>`, short
`--rewarm`); build the `.npy` inputs with the `build_*.py` calls at the top of each script.
Stage 4 gained nothing over stage 3 (35/33 vs 36/34, within noise), so the release is stage 3
(`release/procai_v3_1_*.pt`, step 134500). Numbers per stage: `docs/REASONING_PLAN.md`,
`logs/results_*.txt`.

## Evaluate

```bash
# honest VAL (reproduces the training log number exactly: same 12 fixed batches, seed 999)
PYTHONPATH=src .venv/bin/python eval.py --ckpt checkpoints/procai_v3.pt \
  --tok_path checkpoints/bpe_v3_12000.json --cache data/train_v3full_bpe_v3_12000 \
  --batches 12 --batch 16 --seqlen 1024

# 53-task reasoning benchmark (appends to logs/eval_history.jsonl)
PYTHONPATH=src .venv/bin/python eval_reason.py --ckpt checkpoints/procai_v3.pt \
  --tok_path checkpoints/bpe_v3_12000.json
PYTHONPATH=src .venv/bin/python eval_reason.py --history
```

`chat.py`, `eval.py` and `eval_reason.py` default to the v3 checkpoint, tokenizer
and split, and `eval.py` defaults to the training-log protocol (12 batches x 16 x 1024),
so a bare `python eval.py` reproduces VAL 2.111. To evaluate the release instead, pass
`--ckpt release/procai_v3_1_bf16.pt` (tokenizer embedded; the v3.1 numbers are 36/53 and
34 FIRST). For the 8k lineages pass `--ckpt`, `--tok_path` and `--cache` explicitly,
otherwise VAL is computed over the wrong vocab and the run fails at the end with a
tokenizer-vs-checkpoint mismatch.

`eval_reason.py` scores a task as a hit when the expected answer is a plain
*substring* of the 12-token continuation, so `"7"` is hit by `17`, `"1"` by any
`10`, `"au"` by `because`. The headline 36/53 uses that rule (the v3 base scored
18/53 under it) so `eval_history.jsonl` stays comparable; every run also prints
and logs `STRICT n/53` (word-boundary match, `strict_hits` in the history),
`FIRST n/53` (the answer must come first) and marks the substring-only hits `~~`.
Quote FIRST when claiming the model answers rather than mentions.

On a fresh clone, evaluate the release instead (see README, Reproduce the numbers).
The remaining evals need local training checkpoints:

```bash
PYTHONPATH=src python scripts/eval_numberless.py --ckpts checkpoints/procai_v3.pt checkpoints/procai_v3_stage3.pt
python scripts/longctx_check.py          # prefill == step == forward, 1M-token prefill, recall curve
```

## Post-train (RFT)

```bash
# generation only, one shard of N (defaults: --ckpt checkpoints/procai_v3.pt, auto device)
.venv/bin/python rft.py --problems 400 --k 4 --shard 0 --nshards 4 --traces_out data/rft_traces.jsonl
# then train on the collected traces (repeat the generation for shards 1..3 first,
# rft.py appends every shard to the same jsonl)
.venv/bin/python rft.py --ckpt checkpoints/procai_v3_best.pt \
  --traces_in data/rft_traces.jsonl --out checkpoints/procai_v3_rft2.pt --epochs 2
```

Generation used to be the bottleneck: 400 problems x k=4 x 150 tokens took
~54 min on the 3070 and yielded 14 checker-correct traces. It is now batched
(`generate_batched`, k streams per step), so the same job should land around
13 min - the yield is still the problem, not the clock.

## Ops

Best-VAL watcher (copies the checkpoint aside on every new minimum):

```bash
WATCH_LOG=logs/train_v3.log WATCH_CKPT=checkpoints/procai_v3.pt \
WATCH_BEST=checkpoints/procai_v3_best.pt WATCH_BESTVAL=logs/best_val_v3.txt \
WATCH_TARGET=120000 scripts/best_watch.sh
```

Training ran under systemd user units: `procai-train.service` (training, auto-restart)
and `procai-best.service` (watcher). Both are idle now that v3 finished; `procai-dash`
was retired without a replacement.

## Data and weights

`data/` (corpora, token caches) and `checkpoints/` (weights) are large and
machine-local - they are git-ignored by design. What *is* tracked is the
frozen-split manifests, `logs/best_val*.txt` and `logs/eval_history.jsonl`, so
the honest numbers survive a clean checkout.

Rebuild path: `src/procai/data.py` collects the corpora, `src/procai/bpe.py`
trains the BPE, `src/procai/cachev.py` builds the frozen split. Corpora on
disk now: `mix_v2.jsonl` (9.6 GB / 1.91M docs, the v3 training corpus),
`cosmo_v2.jsonl`, `code_stack.jsonl`, `code_swh.jsonl`, `reasoning.jsonl`.
