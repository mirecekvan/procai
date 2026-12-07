# Model card: ProcAI v3.1 (93M)

> Weights: Apache-2.0. Code: MIT (see `LICENSE`). Every number below is measured in this repository;
> reproduce the 53-task and arithmetic numbers with the commands in the README (the rest need the author's
> local checkpoints - commands in `docs/TRAINING.md`).

## Summary

ProcAI v3.1 is a 93.0M-parameter English language model **without a transformer core**: 14 gated-linear-recurrence
blocks and 2 sliding-window attention blocks (window 512), `d=640`, vocabulary 12,000 (byte-level BPE), tied
embeddings. It was trained from scratch on one RTX 3070 Laptop (8 GB) for 120,000 steps over 1.97B tokens (v3),
then continued for 14,500 steps (0.24B tokens) on synthetic short tasks mixed with a replay of the original corpus
(v3.1). It is a **base model**: it continues text. It is a research artifact, not an assistant.

Files ([GitHub release](https://github.com/mirecekvan/procai/releases/tag/v3.1), also on
[Hugging Face](https://huggingface.co/MirecekVan/procai-v3-1); checksums in `SHA256SUMS.json`):

| file | size | note |
|---|---|---|
| `procai_v3_1_fp32.pt` | 373 MB | exact weights |
| `procai_v3_1_bf16.pt` | 187 MB | half the bytes; same as fp32 except held-out arithmetic (253/400 vs 252) |

Both contain `sd`, `cfg`, `step` and the tokenizer JSON; they load with `torch.load(weights_only=True)`. Numbers are
tokenized **one digit per token** (the v3 base used irregular merges: `125` = `' 1','25'`), so v3.1 must be used
with its embedded tokenizer (`chat.py` does this automatically). The v3 base files are made the same way from
`procai_v3.pt` if wanted.

## What it can and cannot do

| | v3 base | **v3.1** |
|---|---|---|
| 53 fixed tasks (`eval_reason.py`), substring | 18/53 | **36/53** |
| same, word-boundary | 17/53 | 36/53 |
| same, first thing written must be the answer | 15/53 | **34/53** |
| held-out arithmetic (400 problems from a slice never generated for training) | 9 (2 %) | **252 (63 %)** |
| loss on text without digits (192 windows) | **2.234** | 2.283 (+5 % perplexity) |

Held-out arithmetic by tier (40 problems each): add / subtract 2-digit 27 / 35, 3-digit 27 / 29, times <=12 28,
times <=25 10, exact division 12, three-term sum 23, order of operations 22, two-step word problem 39,
**4-digit addition 1** (never trained). It computes short numbers with a learned procedure and has no length
generalisation: `27 + 35` is answered `64`.

The 53 tasks are the test set. The **synthetic** training data contains none of them (the generator drops any example
that contains a test prompt or prompt+answer), and ~10 % of every arithmetic space is held out of training. The web
corpus of the base run was not filtered against them: sentences such as "the capital of France is Paris" occur in it
naturally. What still fails: facts the model does not know (capital of France, largest planet,
symbol of gold, planet nearest the Sun, oxygen, "12 months"), four short commonsense completions
(`Fire is`, `Ice is`, `A bird can`, `A place where books are kept is a`), three sequences, five
arithmetic items and one plural slip (lantern/lanterns). Without training on
the test the ceiling of this model on the 53 is in the high 30s; it is not 53/53.

It writes fluent, confidently wrong English. Do not use it where correctness matters.

## Why it might still be interesting

* Generation state does not grow with context: **~1.35M numbers (~5.4 MB)** for a full conversation, saved, restored
  and forked with `procai.state` (`scripts/state_demo.py`).
* A 1,048,576-token prompt is prefilled in ~47 s on the laptop GPU, under 1 GiB (measured on v3; same architecture).
* ~100 tok/s on one CPU conversation (max-perf mode), ~1,000 tok/s batched (B=128, sampled; i7-11800H).
* The lab notebook: what did not work (multi-token prediction, surprise filtering, four optimizers, rejection-sampling
  and reasoning-mix fine-tuning) and the diagnosis of why the base failed the simple tasks:
  `docs/ideas.md`, `docs/REASONING_PLAN.md`.

## Training

| | |
|---|---|
| base data | `mix_v2`: 1,911,923 documents, 9.6 GB of text; 81 % hash-sampled to 2.03B training tokens, 42M held out |
| base run | 120,000 x 16,384 = 1.97B tokens (~0.97 epoch), Muon + AdamW, WSD schedule, bf16 mixed precision, ~68 h of step time (2.05 s/step) on an 80 W RTX 3070 Laptop |
| continuation | 14,500 steps: synthetic tasks (arithmetic, order of operations, word problems, sequences, short facts, recall; `scripts/make_synth.py`) with a ~127M-token digit-split replay sample of `mix_v2`, ending with 5,000 answer-only steps |
| code | `train_torch.py`; continuation commands in `scripts/overnight.sh`, `scripts/stage2.sh`, `scripts/stage3.sh` (base-train + eval commands in `docs/TRAINING.md`) |

Source families of `mix_v2`, from the collector logs: FineWeb-Edu, DCLM-baseline, Cosmopedia (several subsets),
FineMath, CodeSearchNet. **The exact concatenation that produced `mix_v2.jsonl` was never recorded**
(`docs/STATUS.md`, Known gap 1), so the corpus cannot be rebuilt byte for byte. It is not recorded whether the
separate `code_stack`, `code_swh` and `cosmo_v2` files (~5 GB together) were concatenated into it.

## Limitations, risks, licensing

* Base model, no safety tuning, no instruction tuning. It can produce offensive or false text. Not evaluated for bias.
* English only. Recall beyond ~500 tokens does not work (window size), whatever the context length.
* Numbers longer than ~3 digits and products beyond ~12x12 are unreliable (see above).
* About 5 % more perplexity on ordinary text than the v3 base: the price of the continuation.
* The code in this repository is MIT; the weights are released under Apache-2.0. The source datasets carry
  different licences (and some are gated), which were not individually cleared before this release.
* The training log of the base run (14,438 lines) was lost; its final numbers were re-verified from the checkpoint.

## Citation

Miroslav Vaněk (mirecekvan), 2026. ProcAI v3.1: a 93M-parameter non-transformer language model.
https://github.com/mirecekvan/procai
