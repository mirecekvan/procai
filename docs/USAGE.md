# Generating text

## Generate

```bash
.venv/bin/python chat.py --ckpt release/procai_v3_1_bf16.pt --prompt "Hello" --n 200
```

The release file embeds the digit tokenizer, so no `--tok_path` is needed.

The prompt is fed by `ProcLM.prefill` in parallel chunks of `--prefill_chunk`
(default 1024); `--prefill_chunk 0` streams it one token at a time instead.
Same state math and (verified) the same text either way, so the only reason to
set it to 0 is to reproduce the old numbers.

`--dtype bf16` is ~1.4x faster per token and matches fp32 on every tracked v3.1 number
(36/53, 34 FIRST), so the bf16 file is the release default. (On the v3 base bf16 flipped
one greedy task, 17 instead of 18 - which is why every eval script still defaults to fp32.)
`--dtype int8` is 1.3x for +0.15 VAL. For bulk generation use `--k N` (or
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
identical on both (36/53 on v3.1) and runs 30 s -> 11 s on the GPU.

## Save, restore and fork a conversation

The whole memory of a conversation is the model's streaming state: at most
~1.35M numbers (5.5 MB in fp32, fewer for a prompt shorter than the 512 window),
independent of how long the conversation was. `procai.state` writes it to a file
and reads it back; `repeat_state` branches one conversation into k.

```bash
python scripts/state_demo.py --ckpt release/procai_v3_1_fp32.pt \
  --tok_path checkpoints/bpe_v3_12000_digits.json \
  --prompt "The history of science shows that " --k 4
```

The demo feeds the prompt once, saves the state, restores it, and checks that the
restored continuation is identical (greedy) to both the in-memory one and the
ordinary prompt-to-text path; then it forks k sampled continuations from the
saved state without re-reading the prompt. The state file loads with
`weights_only=True`.
