# ProcAI architecture and code map

## The model (93.0M parameters)

v3.1 continues the v3 base with the same architecture. No attention over the whole context:
each of the 16 blocks is

```
x -> RMSNorm -> depthwise causal conv (k=4) -> residual (x0.5)
  -> RMSNorm -> mixer -> Wv -> residual
  -> RMSNorm -> SiLU MLP (4d) -> residual
```

and the **mixer** is one of two things:

* **PGLR** (14 blocks): a parallel gated linear recurrence.
  `f = sigmoid(Wf h)`, `i = sigmoid(Wi h)`, `z = tanh(Wz h)`,
  `H_t = f_t * H_(t-1) + i_t * z_t`, output `sigmoid(Wo h) * RMSNorm(H)`.
  In training the recurrence is solved for all positions at once with a
  Hillis-Steele associative scan (log2 T rounds); in generation it is one
  multiply-add per channel per token. Forget gates start biased to
  `sigmoid(2) ~ 0.88` so memory survives more than a couple of tokens.
* **Sliding-window attention** (blocks 5 and 11): causal, 8 heads, RoPE, window
  512. Exact recall inside the window, which pure recurrences are bad at.

Shape: vocab 12,000 (byte-level BPE), `d=640`, tied input/output embeddings.

**Why this shape is cheap to run.** Per-conversation state is fixed-size: a conv buffer
per block (16) and one `d`-vector per PGLR block (14), plus a 512-entry KV cache in the two
attention blocks. That is ~1.35M numbers (~5.4 MB in fp32) for the *whole*
conversation, however long it is, so memory and time per generated token do not
grow with context. The three execution paths share the same math and are checked
against each other (`scripts/longctx_check.py`):

| path | use |
|---|---|
| `forward(ids)` | training, whole sequence at once |
| `forward_step(ids, state)` | generation, one token, O(1) |
| `prefill(ids, state)` | feeding a long prompt in parallel chunks, state carried across chunks |

What the design costs: recall beyond the 512 window is the weak spot (see
`docs/BENCHMARKS.md`, needle-recall curve), and 93M parameters is what limits
arithmetic and facts, not the plumbing.

## Code map

| path | what |
|---|---|
| `src/procai/torch_model.py` | `ProcLM` (pure PGLR) and `ProcLMv2` (hybrid with sliding-window attention); parallel associative scan (with incoming `h0`); exact `O(1)` streaming via `forward_step` and exact parallel prefill via `prefill`/`forward_chunk`; v1 -> v2 surgery loader |
| `src/procai/sample.py` | top-k / top-p / repetition penalty (single-row and batched); `generate` and `generate_stateful` (bit-identical, 2.9x faster on v3: 60 vs 21 tok/s) and `generate_batched` (k streams per step, up to 1,500 tok/s) |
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
| `sft.py` | supervised fine-tune on a `{"text"}` jsonl, weights-only output. **Reconstruction** of the lost sft1 script - see `docs/STATUS.md` Known gaps #2 |
| `src/procai/state.py` | save / restore / fork the streaming state of a conversation |
| `scripts/make_synth.py` | synthetic task generator for the v3.1 continuation (arithmetic, word problems, sequences, recall) |
| `scripts/eval_arith.py` | held-out arithmetic tiers: what is computed vs memorised |
| `scripts/eval_numberless.py` | forgetting check: loss on digit-free text, same ids under both tokenizers |
| `scripts/export_release.py` | training checkpoint -> release files with embedded tokenizer (`release/`) |
| `scripts/state_demo.py` | save / restore / fork demo on a release checkpoint |
| `scripts/diagnose.py` | ranking / few-shot / arithmetic probes behind `docs/REASONING_PLAN.md` |
| `scripts/build_corpus.py` | corpus recipes recovered from the collector logs (`mix_v2`, `cosmo_v2`, `code_stack`, `code_swh`, partial `reasoning`) |
| `scripts/best_watch.sh` | best-VAL checkpoint watcher (env-configurable) |
| `docs/ideas.md` | research idea lab - live bets, parked experiments, verdict numbers |
