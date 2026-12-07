"""Generate / chat with trained ProcAI (GPU when present; the model is designed for CPU).
Usage:
  .venv/bin/python chat.py --prompt "Hello" --n 300
  .venv/bin/python chat.py --device cpu --k 8 --prompt "Hello"   # 8 samples, one batch
  (older 8k lineages are local-only; see docs/STATUS.md)
"""
import argparse
import os

os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")  # inductor disk
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", os.path.expanduser("~/.cache/torchinductor"))
# cache: repeat inductor builds 7.3s -> 2.2s (measured; NOT <0.5s, so the
# f-mode amortization gate stays at tokens>=15000 - see sample._mode_order).
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

NPROC = os.cpu_count() or 16
# chat is bursty: keep 2 threads free so the PC never stutters
os.environ.setdefault("OMP_NUM_THREADS", str(max(4, NPROC - 2)))
os.environ.setdefault("OPENBLAS_NUM_THREADS", str(max(4, NPROC - 2)))


def default_ckpt():
    if os.path.exists("release/procai_v3_1_bf16.pt"):
        return "release/procai_v3_1_bf16.pt"
    return "checkpoints/procai_v3.pt"


def resolve_device(choice="auto"):
    """'auto' -> cuda when there is one. Inference is a chat, not training."""
    import torch
    if choice == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if choice == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested but no CUDA device is available")
    return choice


def load_ckpt_torch(path, device="cpu", threads=None, dtype="auto"):
    import torch
    # CPU threads matter only on the CPU path: the decode step is one big
    # bandwidth-bound read, so leave 2 cores to the desktop either way.
    torch.set_num_threads(threads or (max(4, NPROC - 2) if device == "cpu" else 4))
    torch.set_num_interop_threads(1)
    from procai.torch_model import apply_dtype, model_from_ckpt
    model, ck = model_from_ckpt(path, map_location=device)
    model = apply_dtype(model, dtype)
    got = next(model.parameters()).dtype
    print(f"torch ckpt step={ck.get('step')}, cfg={ck['cfg']}, "
          f"device={device}, dtype={dtype}->{str(got).split('.')[-1]}", file=sys.stderr)
    return model


def tokenizer_for(model, tok_path):
    """--tok_path wins; else the tokenizer embedded in a release checkpoint; else the v3 default."""
    from procai.bpe import resolve_tokenizer
    return resolve_tokenizer(model, tok_path)


def generate_torch(model, tok, prompt, n=300, temp=0.8, top_k=40, top_p=0.0,
                   rep_penalty=1.0, ctx=512, prefill_chunk=1024, k=1, report=True,
                   use_compile=None):
    """k=1 is the ordinary single conversation (bit-exact generate_stateful).
    k>1 decodes k continuations of the same prompt in one batched step - same
    state math, up to ~26x the throughput. Always returns a list of k texts."""
    import time
    t0 = time.time()
    try:
        if not hasattr(model, "forward_step"):
            raise AttributeError
        from procai.sample import generate_batched, generate_stateful
    except (ImportError, AttributeError):
        from procai.sample import generate as _gen
        return [_gen(model, tok, prompt, n=n, temp=temp, top_k=top_k, top_p=top_p,
                     rep_penalty=rep_penalty, ctx=ctx)]
    if k > 1:
        info = {}
        out = generate_batched(model, tok, prompt, k=k, n=n, temp=temp, top_k=top_k,
                               top_p=top_p, rep_penalty=rep_penalty, ctx=ctx,
                               prefill_chunk=prefill_chunk, use_compile=use_compile,
                               info=info)
        modes = ",".join(f"B{w}:{m}" for w, m in sorted(info.get("modes", {}).items()))
    else:
        info = {}
        out = [generate_stateful(model, tok, prompt, n=n, temp=temp, top_k=top_k,
                                 top_p=top_p, rep_penalty=rep_penalty, ctx=ctx,
                                 prefill_chunk=prefill_chunk, use_compile=use_compile,
                                 info=info)]
        modes = info.get("mode", "?")
        if info.get("fallback_from"):
            modes += f"(fb:{','.join(info['fallback_from'])})"
    dt = time.time() - t0
    if report:
        from procai.torch_model import model_device
        dev = str(model_device(model)).replace("cuda", "GPU ").replace("cpu", "CPU")
        print(f"[{dev} | {str(next(model.parameters()).dtype).split('.')[-1]} | "
              f"{len(out)} stream(s) | {modes}] {len(tok.encode(prompt))} tok prompt + {n} tok each "
              f"in {dt:.2f}s = {n * len(out) / dt:.0f} tok/s aggregate", file=sys.stderr)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--tok_path", default=None,
                    help="BPE vocab (default: embedded in release ckpt, else v3)")
    ap.add_argument("--prompt", default="Hello, who are you? ")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--top_k", type=int, default=40)
    ap.add_argument("--top_p", type=float, default=0.9,
                    help="nucleus sampling; 0 = off")
    ap.add_argument("--rep_penalty", type=float, default=1.15,
                    help=">1 penalizes repeats; 1 = off")
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--prefill_chunk", type=int, default=1024,
                    help="prompt is fed in parallel chunks of this many tokens "
                         "(0 = one token at a time; same state math either way)")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"],
                    help="auto = cuda if present. CPU: ~60-80 tok/s, batch to ~1,000. "
                         "GPU: ~170 tok/s (~390 compiled), batch to ~11,000")
    ap.add_argument("--no_compile", action="store_true",
                    help="force the eager decode loop (default: auto - compiled "
                         "where measured faster AND amortized, eager "
                         "elsewhere, silent fallback to identical tokens)")
    ap.add_argument("--compile", action="store_true",
                    help="force the compiled decode step (pays ~3 s warmup; "
                         "worth it for n >= 1000 or warmed servers)")
    ap.add_argument("--dtype", default="auto",
                    choices=["auto", "fp32", "bf16", "int8", "w8a16"],
                    help="auto = bf16 on cuda (2x prefill), fp32 on cpu. "
                         "int8 is 1.3x for +0.15 VAL; w8a16 is the fused "
                         "int8-weight decode kernel (CUDA-only, ~half the "
                         "model bytes); see apply_dtype()")
    ap.add_argument("--k", type=int, default=1,
                    help="k parallel continuations of the prompt, decoded as one "
                         "batch (k>1 = throughput mode, 1 = a conversation)")
    args = ap.parse_args()

    ckpt = args.ckpt or default_ckpt()
    if not os.path.exists(ckpt):
        print(f"No checkpoint at {ckpt}. Download the release (see README Quickstart) or pass --ckpt/--tok_path.")
        return
    device = resolve_device(args.device)
    model = load_ckpt_torch(ckpt, device=device, dtype=args.dtype)
    tok = tokenizer_for(model, args.tok_path)
    out = generate_torch(model, tok, args.prompt, n=args.n, temp=args.temp,
                         top_k=args.top_k, top_p=args.top_p,
                         rep_penalty=args.rep_penalty, ctx=args.ctx,
                         prefill_chunk=args.prefill_chunk, k=args.k,
                         use_compile=(False if args.no_compile else
                                      (True if args.compile else None)))
    for i, o in enumerate(out):
        if len(out) > 1:
            print(f"--- k={i + 1}/{len(out)} ---")
        print(o)


if __name__ == "__main__":
    main()
