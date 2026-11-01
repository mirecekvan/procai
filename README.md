# ProcAI

A 93M-parameter language model with **no transformer core**, trained from scratch
on one gaming laptop (RTX 3070 Laptop 8 GB, 80 W) in about 3.5 days, and built to
run on a CPU.

Its mixer is a parallel gated linear recurrence plus two sliding-window attention
layers, so generation costs the same per token at position 100 and position
1,000,000, and the entire state of a conversation is ~5 MB.

| | |
|---|---|
| parameters | 93.0M (16 blocks: 14 recurrent + 2 sliding-window attention, `d=640`, vocab 12k) |
| training | 120,000 steps, 1.97B tokens (~21 tokens/parameter), 1 epoch, from scratch |
| held-out loss | **2.111** (perplexity 8.3) on a frozen validation split |
| decode, CPU (i7-11800H) | ~60 tok/s one conversation, ~1,500 tok/s batched (B=128) |
| decode, GPU (3070 Laptop) | ~190 tok/s one conversation, ~11,900 tok/s batched (B=64) |
| prompt prefill | 1M tokens in ~45 s on the GPU, under 1 GiB of memory |
| state per conversation | ~1.35M numbers (~5 MB), independent of length |

## What this is, honestly

A research artifact, not an assistant. It writes fluent English and then gets
things wrong: on a 53-task check it scores 18/53 by substring match (**17/53**
with word-boundary matching), and real arithmetic is **0 of 14**. Recall from the
prompt works inside the 512-token attention window and collapses just outside it
(measured, `docs/BENCHMARKS.md`). 93M parameters and perplexity 8.3 are the
limit; the plumbing is not.

What it is good for: a small, fully reproducible, non-transformer baseline whose
speed and memory behaviour are measured end to end, plus a lab notebook that keeps
the negative results (multi-token prediction, surprise filtering, four alternative optimizers,
rejection-sampling fine-tuning, supervised fine-tuning: none beat the base model).

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The weights are not in this repository (`checkpoints/procai_v3.pt` is 775 MB and
is not published yet), so you need either them or a retrain (`docs/TRAINING.md`).
With a checkpoint and `checkpoints/bpe_v3_12000.json`:

```bash
python chat.py --prompt "The history of science shows that " --n 100
python chat.py --device cpu --k 8 --prompt "Once upon a time"   # 8 samples in one batch
```

`chat.py` uses the GPU when there is one (`--device cpu` to force the CPU, which
is what the model is designed for).

## Reproduce the numbers

```bash
PYTHONPATH=src python eval.py            # held-out loss, 2.111
PYTHONPATH=src python eval_reason.py     # 53-task check: SCORE and STRICT
python scripts/longctx_check.py          # prefill == step == forward, 1M-token prefill, recall curve
```

## Documentation

| | |
|---|---|
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | the model, why its state is fixed-size, code map |
| [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) | speed, cost per million tokens, long-context behaviour |
| [`docs/TRAINING.md`](docs/TRAINING.md) | setup, training command, data, evaluation, post-training |
| [`docs/USAGE.md`](docs/USAGE.md) | generation, CPU vs GPU, dtypes |
| [`docs/STATUS.md`](docs/STATUS.md) | current results, model lineage, known gaps |
| [`docs/ideas.md`](docs/ideas.md) | experiment log: bets, parked ideas, verdict numbers |

## License

MIT, see [`LICENSE`](LICENSE).
