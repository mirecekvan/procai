# ProcAI

[![Code: MIT](https://img.shields.io/badge/Code-MIT-green.svg)](LICENSE)
[![Weights: Apache-2.0](https://img.shields.io/badge/Weights-Apache--2.0-blue.svg)](docs/MODEL_CARD.md)
[![HF Model](https://img.shields.io/badge/%F0%9F%A4%80-HF_model-yellow.svg)](https://huggingface.co/MirecekVan/procai-v3-1)
[![Release](https://img.shields.io/github/v/release/mirecekvan/procai)](https://github.com/mirecekvan/procai/releases/tag/v3.1)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](requirements.txt)

A **93M-parameter language model with no transformer core**, trained from scratch
on one gaming laptop (RTX 3070 Laptop 8 GB) and built to run on a CPU.

Its mixer is a parallel gated linear recurrence plus two sliding-window attention
layers, so generation costs the same per token at position 100 and position
1,000,000 — and the entire state of a conversation fits in **\~5.4 MB**.

```bash
pip install torch && git clone https://github.com/mirecekvan/procai.git && cd procai
hf download MirecekVan/procai-v3-1 --local-dir release   # or grab the files from Releases
python chat.py --ckpt release/procai_v3_1_bf16.pt --prompt "What is 27 + 35? Answer:" --n 10
```

| | |
|---|---|
| parameters | 93.0M (16 blocks: 14 recurrent + 2 sliding-window attention, `d=640`, vocab 12k) |
| training | 120,000 steps from scratch (1.97B tokens), then 14,500 continuation steps (0.24B tokens, \~8 GPU-hours) on synthetic tasks + replay |
| decode, CPU (i7-11800H) | \~60 tok/s one conversation, \~1,500 tok/s batched (B=128) |
| decode, GPU (3070 Laptop) | \~180 tok/s one conversation, \~12,000 tok/s batched (B=128) |
| prompt prefill | 1M tokens in \~47 s on the GPU, under 1 GiB of memory |
| state per conversation | \~1.35M numbers (\~5.4 MB), independent of length: save, restore and fork it (`docs/USAGE.md`) |

CPU speeds and prefill were measured on the v3 base (architecture unchanged in v3.1); GPU decode was re-measured on the v3.1 release.

## Results

| | **v3** (base) | **v3.1** (continued) |
|---|---|---|
| 53 simple tasks, substring (`eval_reason.py`) | 18/53 | **36/53** |
| same, word-boundary | 17/53 | **36/53** |
| same, first thing written must be the answer | 15/53 | **34/53** |
| held-out arithmetic (400 problems never trained on) | 9 (2 %) | **252 (63 %)** |
| loss on text without digits | **2.234** | 2.283 (+5 % perplexity) |
| numbers are tokenized | irregularly (`125` = `' 1','25'`) | one digit per token |

v3.1 is v3 plus a short continuation on synthetic tasks with the numbers split
into digits and a replay of the original corpus, ending with 5,000 steps of **loss on the answer only**
(+18 held-out points; 3-digit addition 11 -> 27 of 40). It needs the digit tokenizer, which the release file embeds.
How it was found and what each stage did: [`docs/REASONING_PLAN.md`](docs/REASONING_PLAN.md).

## What this is, honestly

A research artifact, not an assistant. It writes fluent English and then gets things wrong.

* **Format was the biggest problem, and it is fixed.** The base model knew most answers but kept writing web
  text instead of the answer (ranking the right answer first: 31/53; greedy: 17/53 word-boundary). Short answer-first training
  moved it to 36/53 word-boundary (34/53 first-answer).
* **It computes short numbers, not numbers.** Held-out 2-3 digit add / subtract are 68-88 %, but products above
  12x12 are 25 %, division 30 %, and **4-digit addition is 1 of 40**: it learned a procedure for the sizes it was
  trained on, with no length generalisation. `27 + 35` gets answered `64` (greedy; sampling varies).
  Its best trick is two-step word problems with small operands: 39/40.
* **Facts it does not know stay wrong** (capital of France, largest planet, symbol of gold): that is the 93M
  parameters, and the 53 tasks are the test set, not training data.
* Recall from the prompt is perfect inside \~250 tokens (10/10) and collapses just outside
  the 512-token attention window (`docs/BENCHMARKS.md`).

What it is good for: a small, largely reproducible, non-transformer baseline (corpus recipe and base
training log excepted - see `docs/STATUS.md` Known gaps) whose speed and memory behaviour are
measured end to end, plus a lab notebook that keeps the negative results (multi-token prediction, surprise
filtering, four alternative optimizers, rejection-sampling and reasoning-mix fine-tuning).

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
hf download MirecekVan/procai-v3-1 --local-dir release
```

(Alternative: download `procai_v3_1_bf16.pt` and `SHA256SUMS.json` from the
[v3.1 release](https://github.com/mirecekvan/procai/releases/tag/v3.1) into `release/`.)

Then generate (the release file embeds the digit tokenizer, so no `--tok_path` anywhere):

```bash
python chat.py --ckpt release/procai_v3_1_bf16.pt --prompt "What is 27 + 35? Answer:" --n 10
python chat.py --ckpt release/procai_v3_1_bf16.pt --device cpu --k 8 --prompt "The history of science shows that "
python scripts/state_demo.py --ckpt release/procai_v3_1_bf16.pt --prompt "The history of science shows that " --k 4
```

`chat.py` uses the GPU when there is one (`--device cpu` for the CPU, which is what the model is designed for).
The weights live in the [v3.1 release](https://github.com/mirecekvan/procai/releases/tag/v3.1), not in git:
`procai_v3_1_fp32.pt` (373 MB) and `procai_v3_1_bf16.pt` (187 MB, same 53-task scores; 253/400 held-out vs 252 on fp32), loadable with
`weights_only=True`; hashes are in `SHA256SUMS.json`. `scripts/export_release.py` rebuilds them from a
training checkpoint; retraining is described in `docs/TRAINING.md`.

> These weights are custom `.pt` files, not a Transformers model: there is no
> `from_pretrained` / pipeline support. The five lines above are the whole API.

## Reproduce the numbers

```bash
PYTHONPATH=src python eval_reason.py --ckpt release/procai_v3_1_bf16.pt --device cpu        # 36/53, FIRST 34/53
PYTHONPATH=src python scripts/eval_arith.py --ckpt release/procai_v3_1_bf16.pt --device cpu  # 253/400 held-out (252 on fp32)
```

Training-time evals (held-out loss, forgetting check, long-context harness) need the author's
local checkpoints; the commands are in [`docs/TRAINING.md`](docs/TRAINING.md).

## Documentation

| | |
|---|---|
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | the model, why its state is fixed-size, code map |
| [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) | speed, cost per million tokens, long-context behaviour |
| [`docs/TRAINING.md`](docs/TRAINING.md) | setup, training command, data, evaluation, post-training |
| [`docs/USAGE.md`](docs/USAGE.md) | generation, CPU vs GPU, dtypes |
| [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) | model card for the weights release (files, measured results, limits, licence) |
| [`docs/REASONING_PLAN.md`](docs/REASONING_PLAN.md) | why the base failed the 53 tasks, what fixed it, stage-by-stage numbers |
| [`docs/STATUS.md`](docs/STATUS.md) | results, model lineage, known gaps |
| [`docs/ideas.md`](docs/ideas.md) | experiment log: bets, parked ideas, verdict numbers |

## Citation

```bibtex
@misc{procai-v3-1,
  author       = {Miroslav Vaněk},
  title        = {ProcAI v3.1: a 93M-parameter non-transformer language model},
  year         = {2026},
  publisher    = {GitHub},
  howpublished = {\url{https://github.com/mirecekvan/procai}},
}
```

Also citable via the GitHub **Cite this repository** button (`CITATION.cff`).

## License

Code: MIT, see [`LICENSE`](LICENSE). Weights: Apache-2.0 (see [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md)).
