"""Inference economics, MEASURED: state bytes at window fill, decode tok/s B=1,
branched decode B=8 (state forks), 1M-token prefill time/VRAM. Every number in
the model card's serving section must come from this script's output - no
projections presented as measurements.

  .venv/bin/python scripts/infer_bench.py --ckpt release/procai_v3_1_bf16.pt --device cuda
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

from branch_select import _nbytes, fork
from procai.bpe import resolve_tokenizer
from procai.torch_model import model_from_ckpt


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/procai_v3.pt")
    ap.add_argument("--tok_path", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--decode_n", type=int, default=200)
    ap.add_argument("--branches", type=int, default=8)
    ap.add_argument("--prefill_n", type=int, default=200000)
    args = ap.parse_args()
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(args.device)
    model, ck = model_from_ckpt(args.ckpt, map_location=args.device)
    model.eval()
    tok = resolve_tokenizer(model, args.tok_path)
    print(f"ckpt {args.ckpt} step={ck.get('step')} on {args.device}", flush=True)

    # 1. state bytes at full window (512+ tokens of filler, bf16/fp32 as loaded)
    fill = tok.encode("The quick brown fox jumps over lazy dogs. " * 40)[:600]
    ids = torch.tensor([fill], device=dev)
    _, st = model.prefill(ids)
    sb = _nbytes(st)
    print(f"STATE full-window: {sb/1e6:.2f} MB", flush=True)

    # 2. decode tok/s, B=1 (argmax loop, first token excluded as warmup)
    states, lg = None, None
    for t in fill[:64]:
        lg, states = model.forward_step(torch.tensor([t], device=dev), states)
    t0 = time.time()
    for _ in range(args.decode_n):
        t = int(torch.argmax(lg[0]))
        lg, states = model.forward_step(torch.tensor([t], device=dev), states)
    dt = time.time() - t0
    print(f"DECODE B=1: {args.decode_n/dt:.0f} tok/s ({dt/args.decode_n*1000:.2f} ms/tok)",
          flush=True)

    # 3. branched decode, TRUE batched: 8 forked states stacked into ONE B=8
    # state, stepped with single forward_step calls (weights read once for all
    # branches - that amortization IS the effect being measured).
    ids = torch.tensor([fill[:64]], device=dev)
    _, st0 = model.prefill(ids)

    def stack(states_list):
        """Batch B forked states into one (recursive: kv caches nest dicts)."""
        v0 = states_list[0]
        if v0 is None:
            return None
        if torch.is_tensor(v0):
            return torch.cat(states_list, dim=0)
        if isinstance(v0, dict):
            return {k: stack([s[k] for s in states_list]) for k in v0}
        if isinstance(v0, (list, tuple)):
            return type(v0)(stack([s[i] for s in states_list]) for i in range(len(v0)))
        return v0

    import copy
    forks = []
    for _ in range(args.branches):
        forks.append([{k: (v.clone() if torch.is_tensor(v) else copy.deepcopy(v))
                       for k, v in s.items()} if isinstance(s, dict) else s for s in st0])
    bst = stack(forks)
    t0 = time.time()
    toks = 0
    lg, bst = model.forward_step(
        torch.tensor([fill[64]] * args.branches, device=dev), bst)
    steps = args.decode_n
    for _ in range(steps):
        t = lg.argmax(-1)
        lg, bst = model.forward_step(t, bst)
        toks += args.branches
    dt = time.time() - t0
    print(f"BRANCHED x{args.branches}: {toks/dt:.0f} tok/s total, "
          f"states {sb*args.branches/1e6:.1f} MB", flush=True)

    # 4. long prefill time + peak VRAM
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    big = (fill * (args.prefill_n // len(fill) + 1))[:args.prefill_n]
    ids = torch.tensor([big], device=dev)
    t0 = time.time()
    model.prefill(ids)
    dt = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0
    print(f"PREFILL {args.prefill_n//1000}k: {dt:.1f}s ({args.prefill_n/dt:,.0f} tok/s) "
          f"peak {peak:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
