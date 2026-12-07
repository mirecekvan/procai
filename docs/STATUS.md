# ProcAI status

Where the v3 model stands, how it got there, and what is still broken.

## Current state

**The model in use is v3.1: `release/procai_v3_1_bf16.pt`, 93.0M params** - the v3 base below plus
14,500 continuation steps (see `docs/REASONING_PLAN.md`), ending with 5,000 answer-only steps.
The table describes the v3 base; architecture is unchanged in v3.1 (CPU speeds and prefill
measured on v3; GPU decode re-measured on the v3.1 release).

| item | value |
|---|---|
| arch | `ProcLMv2` hybrid - 14 PGLR blocks + sliding-window attention at blocks 5 and 11 |
| shape | vocab 12000, `d=640`, 16 blocks, 8 heads, window 512, tied embeddings |
| tokenizer | byte-level BPE 12000, `checkpoints/bpe_v3_12000.json` (3.79 ch/tok prose) |
| data | frozen split `data/train_v3full_bpe_v3_12000` - 2.032B train / 42.07M val tokens (1,548,193 / 31,685 docs) |
| training | 120,000 steps x 16,384 tok (batch 16 x seqlen 1024; `--accum 2` splits the batch, it does not multiply it) = 1.97B tokens (~0.97 epochs, ~21 tok/param = Chinchilla-optimal), Muon+AdamW hybrid, WSD LR, bf16-mixed |
| training speed | **~8.0k tok/s** steady on the 3070 (2.05 s/step, flat from step 0 to 120000), ~68.3 h of pure step time, ~4 days wall clock (2026-09-18 16:59 -> 2026-09-22) with 41 resumes; default 80 W power limit |
| **VAL loss** | **2.111 (ppl 8.26)** on the frozen val split - 3.928 at step 1k |
| **53-task eval** | **18 / 53** (arith 1/8, arith2 0/6, fact 6/14, seq 7/10, common 1/7, recall 3/8) |
| CPU speed | ~100 tok/s one conversation (max-perf), **~1,000 tok/s batched at B=128 sampled** (v3.1 weights, Dec 2026); 21 tok/s re-feeding the growing context |
| GPU speed | ~340 fp32 / ~430 bf16 tok/s one conversation (graphs+sampler), **~10k / ~24k tok/s batched at B=128** (`chat.py --device cuda --k N`) |
| prompt prefill | ~1.5k tok/s CPU, **22-24k tok/s fp32 on the 3070** (chunked parallel, 1M tokens in ~47 s, 0.5 GiB peak); bf16 prefill unmeasured on current code |
| hardware | RTX 3070 Laptop 8GB (train) + i7-11800H 8C/16T (inference), 16GB RAM |

`checkpoints/procai_v3_best.pt` is the best-VAL copy made by the watcher:
step 119000, VAL 2.112. The final step 120000 checkpoint is one hair better
(2.111) - the watcher exited on its step target before seeing it. Within the v3 lineage,
when in doubt use `procai_v3.pt`; when comparing across runs use the `*_best.pt` line.

### Lineage

| lineage | params | vocab | best VAL | 53-task | note |
|---|---|---|---|---|---|
| `procai_L12_mix` | 49.1M | 8000 | 3.648 (legacy tail) | 3/53 | superseded |
| `procai_L12_big` | 49.1M | 8000 | 3.452 (frozen split) | 3/53 | superseded |
| `procai_v3` | 93.0M | 12000 | **2.111** (frozen split) | **18/53** | base |
| `procai_v3_1` (stage 3) | 93.0M | 12000, digit-split numbers | 2.127 (digit-split replay split) | **36/53** (34 first-answer) | **release (2026-12-05)**, see `docs/REASONING_PLAN.md` |

Frozen-val numbers only compare inside a lineage (same split, same protocol),
and the 8k lineages predate the 53-task benchmark, so their 53-task numbers come
from later re-runs. `VAL 2.111` was re-verified end to end with the command in
*Evaluate* in `docs/TRAINING.md`.

### Post-training status (phase 1, not a win yet)

| artifact | what | result |
|---|---|---|
| `checkpoints/procai_v3_sft1.pt` | SFT run, 800 steps on reasoning data (dataset and script are both untracked) | train loss 1.63 -> 0.90; never benchmarked on the 53 tasks |
| `checkpoints/procai_v3_rft1.pt` | RFT on GSM8K, k=4, 400 problems | only 14/400 traces checker-correct (pass@4 = 3.5%); 53-task 17/53, i.e. **-1 vs base** |

Verdict: rejection sampling is starved by the base model - 3.5% yield is not
enough data to move a 93M model, and the round costs ~55 min of GPU before batching
(~13 min now). The
bottleneck is generation quality, not the fine-tune loop. See `docs/ideas.md`.

### Prepared but idle

* `data/reasoning.jsonl` (2.28 GB, 1,591,055 docs) is tokenized into a frozen
  split `data/reasoning_bpe_v3_12000` (731M train / 15.0M val tokens). Only the
  2,000-step #11 pilot ever trained on it (verdict: domain shift, not a gain -
  see `docs/ideas.md` #11); no full run. `logs/reasoning.log`
  records 7,459 GSM8K solutions and then only running kept-counts, so where
  the other 1.58M docs came from is not written down anywhere.

---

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
3. **The `procai-dash` dashboard was not restored.** No spec survives (only the traceback spam);
   training and the best-VAL watcher are unaffected.
4. **Fixed:** the best-VAL watcher used to exit on its step target before checking
   the last VAL line, which is why step 120000 (VAL 2.111) never reached
   `procai_v3_best.pt`. `scripts/best_watch.sh` now does the best-check first and
   exits only once the final save has landed.
5. Generation quality was the active bottleneck on the v3 base: 18/53 *substring* tasks,
   arithmetic near zero, GSM8K pass@4 = 3.5%. v3.1 moved this to 36/53 and 252/400 held-out
   arithmetic - see `docs/REASONING_PLAN.md`; `docs/ideas.md` tracks the remaining bets.
6. **Restore status (2026-10-26).** The weights, corpora and token caches deleted on 2026-09-28 were
   recovered. Still gone: the original 14,438-line `logs/train_v3.log` (overwritten by the trainer's
   restart loop), the old `.venv/` (recreate it per `docs/TRAINING.md` Setup), and `data/rft_traces.jsonl` /
   `procai_v3_rft2.pt`, which never existed (the rft2 run died at `kept=2`). Training finished at
   step 120000; the `procai-train` unit stays disabled.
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
