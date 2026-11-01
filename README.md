# ProcAI - CPU-first, non-Transformer language model

**Project rule: training runs on CUDA (full GPU), inference stays CPU.**
The model is built to be the best CPU-local model; the GPU exists only to
make training faster. `chat.py` / `eval.py --device cpu` never touch CUDA.

**Architecture:** Parallel Gated Linear Recurrence (PGLR) with local depthwise
convolution, plus optional sliding-window attention recall layers (hybrid).
No quadratic attention. `O(n)` time, `O(1)` memory per generated token.

Measured on i7-11800H (8C/16T), the model in use today: 93M params decode at
**53 tok/s** CPU-side with stateful `O(1)` decoding, 21 tok/s when the context
is re-fed (2.5x slower for identical output).

---

## Current state (2026-09-28)

**The model in use is v3: `checkpoints/procai_v3.pt`, 93.0M params.**

| item | value |
|---|---|
| arch | `ProcLMv2` hybrid - 14 PGLR blocks + sliding-window attention at blocks 5 and 11 |
| shape | vocab 12000, `d=640`, 16 blocks, 8 heads, window 512, tied embeddings |
| tokenizer | byte-level BPE 12000, `checkpoints/bpe_v3_12000.json` (3.79 ch/tok prose) |
| data | frozen split `data/train_v3full_bpe_v3_12000` - 2.032B train / 42.07M val tokens (1,548,193 / 31,685 docs) |
| training | 120,000 steps x 16,384 tok (batch 16 x seqlen 1024; `--accum 2` splits the batch, it does not multiply it) = 1.97B tokens (~0.97 epochs, ~21 tok/param = Chinchilla-optimal), Muon+AdamW hybrid, WSD LR, bf16-mixed |
| training speed | **~8.0k tok/s** steady on the 3070 (2.05 s/step, flat from step 0 to 120000), 69.6 h of pure step time, ~4 days wall clock (2026-09-18 16:59 -> 2026-09-22) with 41 resumes; default 80 W power limit |
| **VAL loss** | **2.111 (ppl 8.26)** on the frozen val split - 3.928 at step 1k |
| **53-task eval** | **18 / 53** (arith 1/8, arith2 0/6, fact 6/14, seq 7/10, common 1/7, recall 3/8) |
| CPU speed | 60 tok/s one conversation (83 with `--dtype bf16`), **1,500 tok/s batched at B=128**; 21 tok/s re-feeding the growing context |
| GPU speed | 188 tok/s one conversation, **11,900 tok/s batched at B=64** (`chat.py --device cuda --k N`) |
| prompt prefill | 2.5k tok/s CPU, **22k tok/s fp32 / 45k tok/s bf16 on the 3070** (chunked parallel, 1M tokens in 47 s / 23 s, 0.5 GiB peak) |
| hardware | RTX 3070 Laptop 8GB (train) + i7-11800H 8C/16T (inference), 16GB RAM |

`checkpoints/procai_v3_best.pt` is the best-VAL copy made by the watcher:
step 119000, VAL 2.112. The final step 120000 checkpoint is one hair better
(2.111) - the watcher exited on its step target before seeing it. When in
doubt use `procai_v3.pt`; when comparing across runs use the `*_best.pt` line.

### Lineage

| lineage | params | vocab | best VAL | 53-task | note |
|---|---|---|---|---|---|
| `procai_L12_mix` | 49.1M | 8000 | 3.648 (legacy tail) | 3/53 | superseded |
| `procai_L12_big` | 49.1M | 8000 | 3.452 (frozen split) | 3/53 | superseded |
| `procai_v3` | 93.0M | 12000 | **2.111** (frozen split) | **18/53** | **in use** |

Frozen-val numbers only compare inside a lineage (same split, same protocol),
and the 8k lineages predate the 53-task benchmark, so their 53-task numbers come
from later re-runs. `VAL 2.111` was re-verified end to end with the command in
*Evaluate* below.

### Post-training status (phase 1, not a win yet)

| artifact | what | result |
|---|---|---|
| `checkpoints/procai_v3_sft1.pt` | SFT run, 800 steps on reasoning data (dataset and script are both untracked) | train loss 1.63 -> 0.90; never benchmarked on the 53 tasks |
| `checkpoints/procai_v3_rft1.pt` | RFT on GSM8K, k=4, 400 problems | only 14/400 traces checker-correct (pass@4 = 3.5%); 53-task 17/53, i.e. **-1 vs base** |

Verdict: rejection sampling is starved by the base model - 3.5% yield is not
enough data to move a 93M model, and the round costs ~55 min of GPU. The
bottleneck is generation quality, not the fine-tune loop. See `ideas.md`.

### Long context: no 8192 ceiling, parallel prefill (2026-09-28)

Two things used to make anything past 8k tokens impossible, and both are fixed.
`scripts/longctx_check.py` is the harness (`--sections 1,2,3,4,5,6`); it carries
a copy of the old table so it can still show the failure it replaced.

1. **Decoding died at position 8192.** `ROPE_MAX = 8192` and
   `SlidingWindowAttn.forward_step` sliced `cos[pos:pos+1]` - empty past 8192.
   It did not fail loudly: `cos.view(1,1,-1,dh/2)` resolved happily to
   `[1,1,0,dh/2]`, broadcasting collapsed the token axis to 0, and the decode
   died two lines later on the output reshape
   (`shape '[1, 64]' is invalid for input of size 0`). The same slice was also
   *silently short* for the last rows of any request longer than 8192 (1 of 3
   rows, broadcast over the rest). Fix: `_rope_direct` computes
   `ang = pos * inv` on the spot, in float64 - a float32 angle at pos 1e6
   already carries 1.4e-2 rad of error. No table, no ceiling. Below the old
   boundary the two agree to 2.4e-07.
2. **A prompt could only be fed one token at a time** (53 tok/s), so 1M tokens
   was a 5.2-hour job. `ProcLM.prefill` now feeds it in parallel chunks:
   `scan_recurrence` takes an incoming `h0`, the conv prepends the last 3
   stored samples, attention concatenates the rotated KV prefix with the new
   chunk and masks in absolute positions, and the state (conv samples, `h`,
   KV cache) is carried across chunk boundaries. Same numbers, GEMM speed.

The state math itself is untouched, so the per-token state is still 1,346,560
numbers, 97.3% of it the two 512-wide KV caches - see the tables below for
what that means in practice.

| | before | after |
|---|---|---|
| decode at pos 8192 | crash | ok, finite logits |
| prefill 1M tokens | ~5.2 h (est. 53 tok/s) | **47 s** fp32 / **23 s** bf16 on the 3070, 0.51 GiB peak |
| prefill 1M on CPU | ~5.2 h | ~7 min (2.5k tok/s) |
| 12k-token prompt, 40 generated | 207.6 s | 5.8 s, **byte-identical text** |
| VAL / 53-task | 2.111 / 18 of 53 | 2.111 / 18 of 53 (unchanged) |

### Speed: generation was the bottleneck, now it is 30x faster

**The single-token decode step reads 355 MiB of fp32 weights per token.** That
is the whole story: 93M params x 4 B, from RAM, at 58 tok/s ~= 22 GB/s of
effective bandwidth on this laptop. There is no arithmetic problem to solve -
it is a memory-traffic problem, and the levers are (a) read fewer bytes,
(b) read them once for many streams, (c) stop paying for 3,700 tiny ops.

| lever | what it does | measured | cost |
|---|---|---|---|
| **batch the streams** | state is `[B,...]` at every layer, so B streams read the weights **once** per step | 58 -> **1,500 tok/s** at B=128 (**30x**) | none - exact, verified 16/16 identical to single-stream |
| `bf16` weights | half the bytes, and it is the precision the model was trained in | 58 -> 83 tok/s at B=1 (**1.4x**) | VAL unchanged (2.107 vs 2.111) **but 17/53 instead of 18/53** on the greedy task set - one fact task flips, so every eval script keeps fp32 as the default |
| fused `F.rms_norm` | 6 ops -> 1, 64 norms per token | ~2% | none - bit-identical (max diff 0.0) |
| `int8` dynamic | quarter the bytes | 58 -> 77 tok/s (B=1), 483 (B=8) | **+0.15 VAL** (2.264), deprecated torch API |

| streams | CPU fp32 | CPU bf16 | GPU 3070 fp32 | 1M tokens (CPU B=128) |
|---|---|---|---|---|
| B=1 (a conversation) | 60 | **83** | 177 | 4.6 h |
| B=8 | 333 | 294 | 1,477 | 50 min |
| B=32 | 814 | 515 | 5,729 | 20 min |
| B=64 | 1,184 | 635 | **11,133** | 14 min |
| B=128 | **1,500** | 743 | - | **11 min** |

On the GPU a step costs ~5.5 ms almost regardless of B (kernel-launch bound,
not compute bound), so batching there is nearly free: 63x over one CPU
conversation. Note fp32 *beats* bf16 on the CPU from B=8 up: this CPU has no
native bf16 FMA, so the cast costs more than the saved bandwidth once the
weights are amortized. bf16 is a single-conversation tool, batching is the bulk
tool.

`generate_batched(model, tok, prompt, k=4, ...)` decodes k streams in one step
(`src/procai/sample.py`); prompts of different lengths are bucketed internally
and results come back in input order. `rft.py` now uses it, which is ~4x on
the RFT generation that was documented as its bottleneck. **This is throughput,
not latency** - a single conversation still wants B=1.

Measured and **rejected**, so nobody re-derives them: fusing `Wf/Wi/Wz/Wo` into
one GEMM (saves 0.26 ms/token = 1.6%, needs checkpoint surgery), a KV-cache
ring buffer (the per-step `cat` is 0.07 ms), `torch.compile` on the decode
step (**6x slower** - it is great for the T=1024 prefill and terrible for T=1),
and fp16 (**6x slower**, no native fp16 FMA either).

**Cost per 1M tokens.** Wall-clock measured, *draw* estimated from the TDP
(100 W GPU, 25-35 W CPU - no meter), formula `time x W / 3.6e6 kWh`:

| | time | energy | at 5.5 Kč/kWh | at $0.15/kWh |
|---|---|---|---|---|
| 1M tokens **in** (prefill), GPU fp32 | 47.5 s | 1.3 Wh | **0.007 Kč** | $0.0002 |
| 1M tokens **in** (prefill), GPU bf16 | 23.4 s | 0.65 Wh | **0.004 Kč** | $0.0001 |
| 1M tokens **in** (prefill), CPU | ~7 min | 3.9 Wh | **0.02 Kč** | $0.0006 |
| 1M tokens **out**, one conversation (B=1) | 4.6 h | 126 Wh | 0.7 Kč | $0.019 |
| **1M tokens out, batched B=128** | **11 min** | 15 Wh | **0.08 Kč** | **$0.002** |

Bulk generation got **~9x cheaper per token** than the naive one-at-a-time loop.
Context still costs under a cent per million tokens.

### How much context is actually usable

Feedable is unlimited (1,048,576 tokens prefilled and decoded, no ceiling,
0.51 GiB). Usable is a different question, and it was measured: one secret code
hidden in text, greedy decoding, 10 different codes per point, frozen filler so
the numbers do not move when a doc is edited (`longctx_check.py` section 6).

| needle this far back (context 8192) | exact recall |
|---|---|
| 0 tok (glued to the question) | 0/10 |
| 250 tok | **10/10** |
| 500 tok | 0/10 |
| 1000 / 2000 / 4000 tok | 0/10 |
| *floor: no filler at all, 64-token context* | *6/10* |
| *middle of 1k / 4k / 16k / 65k / 131k / 262k* | *0/3 at every length* |

Two things, and the second is the real headline. The cliff sits exactly where
the architecture puts it - recall is perfect at 250 tokens back and gone by 500,
i.e. at the edge of the 512 window - and **context length itself never breaks
anything**: 0/3 at every length from 1k to 262k, with the prefill rate flat at
~22k tok/s. But the *floor* is 6/10, and at 0 tokens back the model answers
"not a secret, but a secret" instead of the number that is sitting in front of
it. It is pattern-completing, not retrieving: it needs some distance for the
retrieval signal to beat the local repetition of the question's own wording.

So the binding limit is 93M parameters and ppl 8.3, not the context plumbing.
The plumbing is no longer the bottleneck - the model is.

**What a bigger window would cost, measured.** The window is only a mask, so
it can be turned on the trained checkpoint and priced directly. Decode speed at
a *full* cache, B=1 on the i7:

| window | tok/s | KV per stream | 4 streams |
|---|---|---|---|
| 512 (as trained) | 57 | 5 MiB | 0.02 GiB |
| 2048 | 52 (-9%) | 20 MiB | 0.08 GiB |
| 8192 | 37 (-35%) | 80 MiB | 0.31 GiB |
| 32768 | **16 (-73%)** | 320 MiB | 1.25 GiB |

So 32k *is* affordable in speed terms (16 tok/s is still usable to talk), and
2048 is almost free. But note what it does to the batching result above: 320
MiB per stream is 41 GiB at B=128, so **a 32k window and the 1,500 tok/s
throughput are in direct conflict** - the KV cache stops being a rounding error
and starts being the whole budget.

And it does not work by flipping a switch. Same 8k context, same 3 codes, same
250-token distance - only the mask changed:

| window at eval time | recall at 250 tok back |
|---|---|
| 512 (as trained) | **3/3** |
| 32768 | **0/3** |

Raising the window on the untrained checkpoint *destroys* recall that already
worked, because the attention distribution over 32k keys has never been trained
(relative RoPE extrapolates the formula, not the behaviour - the model has only
ever seen distances under 1024). Long context here is a retrain at long seqlen,
not a config change. The experiment to settle it is in `ideas.md` #15.

**Would 1M context fit on this machine?** Yes, and it already does - measured
on the 3070, v3 as it stands (window 512):

| | prefill 1M tokens | peak VRAM | decode after it |
|---|---|---|---|
| window 512 (today) | **45 s** | 0.82 GiB | 188 tok/s |
| window 32768 (hypothetical, untrained) | 2 min | 1.26 GiB | 50 tok/s |
| window 32768 on the CPU instead | 2 min | 320 MiB/stream RAM | 16 tok/s |

So the hardware is not the wall for a million tokens of context - the model is.
What does not fit is *training* at that length: the unembedding alone is
1M x 12,000 x 4 B = 48 GB, so a 1M-token training sequence is impossible on an
8 GB card whatever the architecture. A 32k training sequence is plausible at
batch 1 with `--ce_chunks` and `--ckpt_blocks` (that is what they are for).

### Prepared but idle

* `data/reasoning.jsonl` (2.28 GB, 1,591,055 docs) is tokenized into a frozen
  split `data/reasoning_bpe_v3_12000` (731M train / 15.0M val tokens). **No
  training run has ever used it** - it is the obvious next experiment
  (continue v3 from step 120000 on the reasoning mix). `logs/reasoning.log`
  records 7,459 GSM8K solutions and then only running kept-counts, so where
  the other 1.58M docs came from is not written down anywhere.

---

## Layout

| path | what |
|---|---|
| `src/procai/torch_model.py` | `ProcLM` (pure PGLR) and `ProcLMv2` (hybrid with sliding-window attention); parallel associative scan (with incoming `h0`); exact `O(1)` streaming via `forward_step` and exact parallel prefill via `prefill`/`forward_chunk`; v1 -> v2 surgery loader |
| `src/procai/sample.py` | top-k / top-p / repetition penalty (single-row and batched); `generate` and `generate_stateful` (bit-identical, 2.5x faster on v3: 60 vs 21 tok/s) and `generate_batched` (k streams per step, up to 1,500 tok/s) |
| `src/procai/cachev.py` | frozen train/val split cache (doc-level sha1 split + manifest, so VAL stays comparable across resumes) |
| `src/procai/data.py` | dataset collection (FineWeb-Edu, DCLM/Cosmopedia/Finemath mix, code-search-net, the-stack-v2 content via Software Heritage S3); stable sha1 dedup with restart-safe sidecar |
| `src/procai/bpe.py` | byte-level BPE tokenizer |
| `src/procai/muon.py` | Muon (Newton-Schulz orthogonalized momentum) + hybrid split with AdamW |
| `src/procai/optim.py` | Lion, SophiaH-lite, MuonClip, ScheduleFreeAdamW, ShampooLite (experiment shelf) |
| `src/procai/patch.py` | NGramEntropy - entropy-patch density probe for future BLT/MegaByte tokenization (research, not wired into training) |
| `train_torch.py` | training entry point (float32, bf16-mixed, optional compile) |
| `chat.py` | generate / chat with a trained checkpoint |
| `eval.py` | perplexity on the frozen val split + generation speed |
| `eval_reason.py` | 53 verifiable tasks (arithmetic, facts, sequences, commonsense, recall) with history in `logs/eval_history.jsonl` |
| `scripts/longctx_check.py` | long-context harness: RoPE at the old 8192 boundary, chunked prefill == `forward_step` == `forward()`, decode past 8192, prefill throughput, identical-text check, needle-recall curve, decode throughput by dtype x batch |
| `rft.py` | rejection-sampling fine-tune loop (GSM8K, `#### N` checker) |
| `sft.py` | supervised fine-tune on a `{"text"}` jsonl, weights-only output. **Reconstruction** of the lost sft1 script - see Known gaps #2 |
| `scripts/build_corpus.py` | corpus recipes recovered from the collector logs (`mix_v2`, `cosmo_v2`, `code_stack`, `code_swh`, partial `reasoning`) |
| `scripts/best_watch.sh` | best-VAL checkpoint watcher (env-configurable) |
| `ideas.md` | research idea lab - live bets, parked experiments, verdict numbers |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch datasets tokenizers numpy        # + boto3 for the SWH code fetcher
```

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

## Generate

```bash
.venv/bin/python chat.py --ckpt checkpoints/procai_v3.pt \
  --tok_path checkpoints/bpe_v3_12000.json --prompt "Hello" --n 200
```

The prompt is fed by `ProcLM.prefill` in parallel chunks of `--prefill_chunk`
(default 1024); `--prefill_chunk 0` streams it one token at a time instead.
Same state math and (verified) the same text either way, so the only reason to
set it to 0 is to reproduce the old numbers.

`--dtype bf16` is ~1.4x faster per token (VAL 2.107 vs 2.111) but flips one of
the 53 greedy tasks, 17 instead of 18 - fine for chatting, not for a tracked
number, which is why every eval script defaults to fp32. `--dtype int8` is
1.3x for +0.15 VAL. For bulk generation use `--k N` (or
`procai.sample.generate_batched`): k streams per step, exact.

### CPU / GPU switcher

`chat.py --device {auto,cpu,cuda}`. It is not one code path with a flag: the two
devices are optimized differently, because they are bottlenecked differently.

| | CPU i7-11800H | GPU 3070 Laptop |
|---|---|---|
| what limits it | **memory bandwidth** - 355 MiB of weights per token from RAM | **kernel launches** - ~5.3 ms/step no matter how big B is |
| 1 stream | 60 tok/s (83 bf16) | 188 tok/s |
| batched | 1,500 tok/s (B=128) | **11,900 tok/s** (B=64) |
| long prefill | 2.5k tok/s | 22k fp32 / 45k bf16 |
| dtype default | fp32 (bf16 flips a greedy task) | **bf16** (2x on prefill, a wash on decode) |
| threads | 14 (leave 2 to the desktop) | 4 (nothing CPU-bound) |

So: GPU wins 3x on a conversation and 8x on a batch, and wins 20x on a long
prompt. `--dtype auto` picks bf16 on CUDA and fp32 on the CPU, because those
are the right defaults *for those bottlenecks* - the flag is not there to be
pretty, each half is a measured decision. Every run prints its own rate:

```
$ chat.py --device cuda --k 8 --prompt "..." --n 200
[GPU :0 | bfloat16 | 8 stream(s)] 6 tok prompt + 200 tok each in 1.42s = 1129 tok/s aggregate
```

`eval.py` and `eval_reason.py` take the same `--device`; the 53-task score is
identical on both (18/53) and runs 30 s -> 11 s on the GPU.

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

`chat.py`, `eval.py` and `eval_reason.py` now default to the v3 checkpoint,
tokenizer and split, and `eval.py` defaults to the training-log protocol
(12 batches x 16 x 1024), so a bare `python eval.py` reproduces VAL 2.111. For
the 8k lineages pass `--ckpt`, `--tok_path` and `--cache` explicitly, otherwise
VAL is computed over the wrong vocab and the run fails at the end with a
tokenizer-vs-checkpoint mismatch.

`eval_reason.py` scores a task as a hit when the expected answer is a plain
*substring* of the 12-token continuation, so `"7"` is hit by `17`, `"1"` by any
`10`, `"au"` by `because`. The tracked 18/53 uses that rule and stays the
headline so `eval_history.jsonl` remains comparable; every run now also prints
and logs `STRICT n/53` (word-boundary match, `strict_hits` in the history) and
marks the substring-only hits `~~`. Quote the strict number when claiming
reasoning ability.

## Post-train (RFT)

```bash
# generation only, one shard of N (defaults: --ckpt checkpoints/procai_v3_best.pt, cuda)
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

systemd user units: `procai-train.service` (training, auto-restart),
`procai-best.service` (watcher), `procai-dash.service` (**broken**, see below).

## Data and weights

`data/` (corpora, token caches) and `checkpoints/` (weights) are large and
machine-local - they are git-ignored by design. What *is* tracked is the
frozen-split manifests, `logs/best_val*.txt` and `logs/eval_history.jsonl`, so
the honest numbers survive a clean checkout.

Rebuild path: `src/procai/data.py` collects the corpora, `src/procai/bpe.py`
trains the BPE, `src/procai/cachev.py` builds the frozen split. Corpora on
disk now: `mix_v2.jsonl` (9.6 GB / 1.91M docs, the v3 training corpus),
`cosmo_v2.jsonl`, `code_stack.jsonl`, `code_swh.jsonl`, `reasoning.jsonl`.

## Known gaps (as of 2026-11-01)

Status of the 2026-09-28 list after the restore/review pass:

1. **The v3 corpus recipe is only partly reproducible.** `scripts/build_corpus.py`
   now holds the stream lists and per-part caps recovered from
   `logs/mix_v2*.log`, `cosmo_v2.log`, `code_stack.log`, `code_swh.log`. It cannot
   give the same bytes: `mix_v2` run 1 resumed an unlogged ~2.6 GB file, and the
   reasoning corpus has a known GSM8K part (7,459 docs) and ~1.58M docs whose
   source was never recorded. Treat a rebuild as a new lineage.
2. **The SFT script was lost; `sft.py` is a reconstruction.** Same job shape as
   `logs/sft1.log` (800 steps, weights-only output), but hyper-parameters are
   defaults, not the original's, and it has not been checked against sft1.
3. **`procai-dash.service` / `dashboard.py`: not restored.** No spec survives
   (only the traceback spam). The unit stays disabled; delete
   `~/.config/systemd/user/procai-dash.service` if you do not want it back.
4. **Fixed:** the best-VAL watcher used to exit on its step target before checking
   the last VAL line, which is why step 120000 (VAL 2.111) never reached
   `procai_v3_best.pt`. `scripts/best_watch.sh` now does the best-check first and
   exits only once the final save has landed.
5. Generation quality is the active bottleneck: 18/53 *substring* tasks (see
   *Evaluate* for the strict score), arithmetic still near zero, GSM8K
   pass@4 = 3.5%. `ideas.md` tracks the bets.
6. **Restore status.** The weights, corpora and token caches that went to the
   trash on 2026-09-28 were put back on 2026-10-26 (nothing is left in the trash
   for this project). Still gone: the original 14,438-line `logs/train_v3.log`
   (overwritten by `procai-train.service`'s restart loop), the old `.venv/`
   (recreate it per *Setup*), and `data/rft_traces.jsonl` / `procai_v3_rft2.pt`, which
   never existed (the rft2 run died at `kept=2`). `procai-train.service` is
   **disabled**: v3 finished at step 120000, and the unit's `systemd-inhibit`
   wrapper also fails with "Access denied" outside an interactive session, so
   re-enable it only after fixing that.
7. **Earlier docs overstated the v3 token count** (3.93B, i.e. batch x accum x
   seqlen). `train_torch.py` splits `--batch` into `--accum` micro-batches, so a
   step is 16 x 1024 = 16,384 tokens and the run saw 1.97B tokens. CPU-era
   training (49M `L12` lineage, fp32, b16/s256) ran at ~1.5k tok/s; `--bf16`
   on this CPU is 2.3x slower (no AVX512-BF16), so CPU training never used
   mixed precision.
8. **Fixed in the 2026-11-01 review:** `train_torch.py` stamped `step=--steps` on
   the final save even when `--resume` started past it (weights from step N,
   label < N); `rft.py` trained on pad tokens as if they were token 0 and its
   default `--out` silently overwrote `procai_v3_rft1.pt`.

## License

Private research project. All rights reserved.
