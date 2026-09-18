# ProcAI - CPU-first, non-Transformer language model

**Project rule: training runs on CUDA (full GPU), inference stays CPU.**
The model is built to be the best CPU-local model; the GPU exists only to
make training faster. `chat.py` / `eval.py --device cpu` never touch CUDA.

**Architecture:** Parallel Gated Linear Recurrence (PGLR) with local depthwise
convolution, plus optional sliding-window attention recall layers (hybrid).
No quadratic attention. `O(n)` time, `O(1)` memory per generated token.

Measured on i7-11800H (8C/16T): 49M params generate at ~95 tok/s on CPU
with stateful decoding, ~30 tok/s with plain context re-feeds.

## Layout

- `src/procai/torch_model.py` - ProcLM (pure PGLR) and ProcLMv2 (hybrid with
  sliding-window attention layers); parallel associative scan; exact O(1)
  streaming via `forward_step`
- `src/procai/sample.py` - top-k / top-p / repetition penalty; `generate` and
  `generate_stateful` (bit-identical, 4x faster)
- `src/procai/cachev.py` - frozen train/val split cache (doc-level sha1 split
  + manifest, so VAL stays comparable across resumes)
- `src/procai/data.py` - dataset collection (DCLM, Cosmopedia, FineWeb-Edu,
  python code); stable sha1 dedup with restart-safe sidecar
- `src/procai/bpe.py` - byte-level BPE tokenizer (vocab 8000)
- `src/procai/muon.py` - Muon optimizer + hybrid split with AdamW
- `train_torch.py` - training entry point (float32, optional bf16, compile)
- `chat.py` - generate / chat with a trained checkpoint
- `eval.py` - perplexity on the frozen val split + generation speed
- `eval_reason.py` - 53 verifiable tasks (arithmetic, facts, sequences,
  commonsense, recall) with history in `logs/eval_history.jsonl`
- `scripts/best_watch.sh` - best-VAL checkpoint watcher (env-configurable)
- `ideas.md` - research idea lab

## Run

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch datasets tokenizers numpy
PYTHONPATH=src python train_torch.py --resume --steps 2000
PYTHONPATH=src python chat.py --ckpt checkpoints/model.pt --tok_path checkpoints/bpe.json --prompt "Hello" --n 200
PYTHONPATH=src python eval_reason.py --ckpt checkpoints/model.pt --history
```

## Data and weights

`data/` (corpora, token caches) and `checkpoints/` (weights) are large and
machine-local - they are git-ignored by design. See `src/procai/data.py` for
reproducing the dataset, `src/procai/cachev.py` for the frozen split.

## License

Private research project. All rights reserved.
