"""Honest eval: VAL on the frozen split (legacy tail fallback) + generation speed.
Usage: .venv/bin/python eval.py [--ckpt release/procai_v3_1_bf16.pt] [--batches 12]

Val set = frozen val split (see procai.cachev) when present, else last 512k
tokens of the cache with a fixed seed -> comparable across ckpts.
Caveat (legacy mode only): training samples uniformly incl. the tail region,
so it is slightly contaminated. Still valid for relative tracking.
"""
import argparse
import os
import sys
import time
from glob import glob

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

import numpy as onp
import torch
import torch.nn.functional as F

VAL_TOKENS = 512 * 1024


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/procai_v3.pt")
    ap.add_argument("--tok_path", default=None,
                    help="tokenizer for GEN speed test (default: embedded in release ckpt, else v3)")
    ap.add_argument("--cache", default="data/train_v3full_bpe_v3_12000",
                    help="val token source: a frozen-split prefix or an .npy "
                         "(with or without the .npy suffix). Default is the v3 "
                         "split; the 8k lineages need their own (e.g. "
                         "data/mix_big_bpe_mix8000)")
    ap.add_argument("--batches", type=int, default=12)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seqlen", type=int, default=1024)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--device", default="cpu",
                    help="eval device: cpu (default, inference stays CPU) or cuda")
    ap.add_argument("--dtype", default="fp32", choices=["auto", "fp32", "bf16", "int8"],
                    help="inference precision (procai.torch_model.apply_dtype). "
                         "fp32 keeps the tracked v3-base 2.111 (bf16 2.107); v3.1 replay-split 2.127 both dtypes")
    args = ap.parse_args()
    if not os.path.exists(args.ckpt):
        raise SystemExit(f"{args.ckpt} not found - download the release (README Quickstart) "
                         f"or pass --ckpt to a local training checkpoint")

    nproc = os.cpu_count() or 16
    torch.set_num_threads(args.threads or nproc)
    torch.set_num_interop_threads(1)

    from procai.bpe import resolve_tokenizer
    from procai.cachev import has_split, split_paths
    from procai.torch_model import apply_dtype, model_from_ckpt

    model, ck = model_from_ckpt(args.ckpt, map_location=args.device)
    model = apply_dtype(model, args.dtype)
    model.to(args.device)
    dev = torch.device(args.device)
    vocab = model.E.num_embeddings
    print(f"ckpt step={ck.get('step')}, cfg={ck['cfg']}, params={model.n_params()/1e6:.1f}M, "
          f"dtype={args.dtype}")

    def _splits():
        return sorted(p[:-len("_manifest.json")]
                      for p in glob("data/*_manifest.json"))

    acache = args.cache
    prefix = acache[:-4] if acache.endswith(".npy") else acache
    legacy = False
    if has_split(prefix):
        _, va_p, _ = split_paths(prefix)
        print(f"frozen split detected: VAL from {va_p} (train contamination-free)")
        acache = va_p
    elif os.path.exists(acache):
        legacy = True
        print(f"WARNING: no frozen split for {prefix} -> LEGACY val (tail of {acache}).")
        print("         NOT comparable with the training log's frozen-val numbers.")
        avail = _splits()
        if avail:
            print("available frozen splits (pass --cache <prefix>):\n  " +
                  "\n  ".join(avail))
    else:
        avail = _splits()
        raise SystemExit(
            f"val source not found: {acache}\n"
            "available frozen splits (pass --cache <prefix> or <prefix>.npy):\n  " +
            ("\n  ".join(avail) if avail else "(none in data/*_manifest.json)"))
    ids = onp.load(acache)
    if legacy:
        val = ids[len(ids) - VAL_TOKENS:]
    else:
        # frozen val: sample over the WHOLE val file with seed 999 - the exact
        # protocol of train_torch.val_loss, so --batch/--seqlen/--batches equal
        # to the train run reproduce the log's VAL number
        val = ids
    print(f"cache tokens={len(ids)}, val tokens={len(val)}"
          + (" (LEGACY tail)" if legacy else " (full frozen val, seed 999)"))
    rng = onp.random.default_rng(1234 if legacy else 999)  # fixed -> same batches every run
    N = len(val)
    tot, n = 0.0, 0
    t0 = time.time()
    with torch.no_grad():
        for _ in range(args.batches):
            starts = rng.integers(0, N - args.seqlen - 1, size=args.batch)
            b = torch.tensor(
                onp.stack([val[s:s + args.seqlen] for s in starts]), dtype=torch.long,
                device=dev)
            logits = model(b[:, :-1])
            loss = F.cross_entropy(logits.reshape(-1, vocab), b[:, 1:].reshape(-1))
            tot += loss.item() * args.batch
            n += args.batch
    dt = time.time() - t0
    vl = tot / n
    print(f"VAL loss={vl:.3f} ppl={onp.exp(vl):.1f} ({args.batches} batches, {dt:.0f}s)")

    # generation speed
    tok = resolve_tokenizer(model, args.tok_path)
    if tok.vocab_size != vocab:
        raise SystemExit(f"ERROR: tokenizer vocab {tok.vocab_size} != ckpt vocab "
                         f"{vocab} - wrong --tok_path for this checkpoint "
                         f"(v3: bpe_v3_12000.json; digit ckpts: bpe_v3_12000_digits.json or embedded)")
    out = tok.encode("The history of science shows that ")
    t0 = time.time()
    with torch.no_grad():
        for _ in range(50):
            w = torch.tensor([out[-128:]], dtype=torch.long, device=dev)
            logits = model(w)[0, -1]
            out.append(int(torch.argmax(logits)))
    dt = time.time() - t0
    print(f"GEN {50/dt:.0f} tok/s (greedy, ctx<=128)")


if __name__ == "__main__":
    main()
