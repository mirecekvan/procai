# ProcAI benchmarks: speed, cost, context

All numbers measured on an i7-11800H (8C/16T) and an RTX 3070 Laptop 8 GB.

### Measurement protocol (binding for every benchmark in this repo)

- GPU runs LOCKED at maximum clocks (`nvidia-smi -pm 1`, `-lgc 2100,2100`,
  persistence on). Effective ceiling under load is ~1830 MHz (laptop power
  cap, not heat). Never benchmark on boost-managed clocks: idle
  downclocks to ~1400 MHz and needs ~10-30 s to ramp, which showed up as
  +-20 % noise across single runs (2026-12-07).
- OS in max-performance mode (CPU governor + NVIDIA profile).
- Every number is a TIGHT CLUSTER of 3-5 warmed runs (1 throwaway run
  first), never a single run. Publish conservative centers, never maxima.
- Rerun the headline cells after any change to the measured path.

### Long context: no 8192 ceiling, parallel prefill (2026-09-28)

Two things used to make anything past 8k tokens impossible, and both are fixed.
`scripts/longctx_check.py` is the harness (`--sections 1,2,3,4,5,6,7`); it carries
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

The state math itself is untouched, so the per-conversation state is still 1,350,400
numbers, 97.1% of it the two 512-wide KV caches - see the tables below for
what that means in practice.

| | before | after |
|---|---|---|
| decode at pos 8192 | crash | ok, finite logits |
| prefill 1M tokens | ~5.2 h (est. 53 tok/s) | **47 s** fp32 / **23 s** bf16 on the 3070, 0.51 GiB peak |
| prefill 1M on CPU | ~5.2 h | ~7 min (2.5k tok/s) |
| 12k-token prompt, 40 generated | 207.6 s | 5.8 s, **byte-identical text** |
| VAL / 53-task | 2.111 / 18 of 53 | 2.111 / 18 of 53 (unchanged) |

### Speed: generation was the bottleneck, now it is ~26x faster

**The single-token decode step reads 355 MiB of fp32 weights per token.** That
is the whole story: 93M params x 4 B, from RAM, at 60 tok/s ~= 22 GB/s of
effective bandwidth on this laptop. There is no arithmetic problem to solve -
it is a memory-traffic problem, and the levers are (a) read fewer bytes,
(b) read them once for many streams, (c) stop paying for 3,700 tiny ops.

| lever | what it does | measured | cost |
|---|---|---|---|
| **batch the streams** | state is `[B,...]` at every layer, so B streams read the weights **once** per step | 60 -> **1,500 tok/s** at B=128 (**~26x**) | none - exact, verified 16/16 identical to single-stream |
| `bf16` weights | half the bytes, and it is the precision the model was trained in | 60 -> 83 tok/s at B=1 (**1.4x**) | VAL unchanged (2.107 vs 2.111) **but 17/53 instead of 18/53** on the greedy task set - one fact task flips, so every eval script keeps fp32 as the default (v3 base; on v3.1 bf16 matches fp32 at 36/53) |
| fused `F.rms_norm` | 6 ops -> 1, 64 norms per token | ~2% | none - bit-identical (max diff 0.0) |
| `int8` dynamic | quarter the bytes | 60 -> 77 tok/s (B=1), 483 (B=8) | **+0.15 VAL** (2.264), deprecated torch API |

| streams | CPU fp32 | CPU bf16 | GPU 3070 fp32 | 1M tokens (CPU B=128) |
|---|---|---|---|---|
| B=1 (a conversation) | 60 | **83** | 180 | 4.6 h |
| B=8 | 333 | 294 | 1,477 | 50 min |
| B=32 | 814 | 515 | 5,729 | 20 min |
| B=64 | 1,184 | 635 | 9,600 | 14 min |
| B=128 | **1,500** | 743 | **12,000** | **11 min** |

On the GPU a step costs ~5.5 ms almost regardless of B (kernel-launch bound,
not compute bound), so batching there is nearly free: 66x over one GPU
conversation. Note fp32 *beats* bf16 on the CPU from B=8 up: this CPU has no
native bf16 FMA, so the cast costs more than the saved bandwidth once the
weights are amortized. bf16 is a single-conversation tool, batching is the bulk
tool. On the GPU, bf16 decode re-measured on v3.1 is ~180 tok/s at B=1 (a wash
vs fp32, as claimed above), batching faster (B=64 ~11k, B=128 ~23k).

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
| **1M tokens out, batched B=128** | **11 min** | 5.5 Wh | **0.03 Kč** | **$0.0008** |

Bulk generation got **~23x cheaper per token** than the naive one-at-a-time loop.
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
MiB per stream is 40 GiB at B=128, so **a 32k window and the 1,500 tok/s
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
not a config change. The experiment to settle it is in `docs/ideas.md` #15.

**Would 1M context fit on this machine?** Yes, and it already does - measured
on the 3070, v3 as it stands (window 512):

| | prefill 1M tokens | peak VRAM | decode after it |
|---|---|---|---|
| window 512 (today) | **47 s** | 0.51 GiB | ~180 tok/s |
| window 32768 (hypothetical, untrained) | 2 min | 1.26 GiB | 50 tok/s |

So the hardware is not the wall for a million tokens of context - the model is.
What does not fit is *training* at that length: the unembedding alone is
1M x 12,000 x 4 B = 48 GB, so a 1M-token training sequence is impossible on an
8 GB card whatever the architecture. A 32k training sequence is plausible at
batch 1 with `--ce_chunks` and `--ckpt_blocks` (that is what they are for).
