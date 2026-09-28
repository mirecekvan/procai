"""Generate / chat with trained ProcAI (CPU, streams token by token).
Usage:
  .venv/bin/python chat.py --prompt "Hello" --n 300
  .venv/bin/python chat.py --ckpt checkpoints/procai_L12_mix.pt --tok_path checkpoints/bpe_mix8000.json --prompt "Hello"
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

NPROC = os.cpu_count() or 16
# chat is bursty: keep 2 threads free so the PC never stutters
os.environ.setdefault("OMP_NUM_THREADS", str(max(4, NPROC - 2)))
os.environ.setdefault("OPENBLAS_NUM_THREADS", str(max(4, NPROC - 2)))


def default_ckpt():
    return "checkpoints/procai_torch.pt"


def load_tok(tok_path=None):
    bpe_path = tok_path or "checkpoints/bpe_tokenizer.json"
    if not os.path.exists(bpe_path):
        raise SystemExit(f"tokenizer not found: {bpe_path} (pass --tok_path)")
    from procai.bpe import BPETokenizer
    return BPETokenizer.load(bpe_path)


def load_ckpt_torch(path, threads=None, dtype="fp32"):
    import torch
    torch.set_num_threads(threads or max(4, NPROC - 2))
    torch.set_num_interop_threads(1)
    from procai.torch_model import apply_dtype, model_from_ckpt
    model, ck = model_from_ckpt(path)
    model = apply_dtype(model, dtype)
    print(f"torch ckpt step={ck.get('step')}, cfg={ck['cfg']}, dtype={dtype}", file=sys.stderr)
    return model


def generate_torch(model, tok, prompt, n=300, temp=0.8, top_k=40, top_p=0.0,
                   rep_penalty=1.0, ctx=512, prefill_chunk=1024):
    try:
        from procai.sample import generate_stateful as _gen
        if not hasattr(model, "forward_step"):
            raise AttributeError
    except (ImportError, AttributeError):
        from procai.sample import generate as _gen
    return _gen(model, tok, prompt, n=n, temp=temp, top_k=top_k, top_p=top_p,
                rep_penalty=rep_penalty, ctx=ctx, prefill_chunk=prefill_chunk)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--tok_path", default=None,
                    help="BPE vocab (fresh mix run: checkpoints/bpe_mix8000.json)")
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
    ap.add_argument("--dtype", default="fp32", choices=["fp32", "bf16", "int8"],
                    help="inference precision: bf16 is ~1.5x faster with no "
                         "quality cost (VAL 2.1048 vs 2.1113), int8 ~1.3x for "
                         "+0.15 VAL. See procai.torch_model.apply_dtype")
    args = ap.parse_args()

    ckpt = args.ckpt or default_ckpt()
    if not os.path.exists(ckpt):
        print("No checkpoint yet. Train first: .venv/bin/python train_torch.py --data mix --steps 6000")
        return
    tok = load_tok(args.tok_path)
    model = load_ckpt_torch(ckpt, dtype=args.dtype)
    print(generate_torch(model, tok, args.prompt, n=args.n, temp=args.temp,
                         top_k=args.top_k, top_p=args.top_p,
                         rep_penalty=args.rep_penalty, ctx=args.ctx,
                         prefill_chunk=args.prefill_chunk))


if __name__ == "__main__":
    main()
