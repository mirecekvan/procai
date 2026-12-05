"""Supervised fine-tune: plain next-token loss on a jsonl of {"text": ...} docs,
starting from a pretrained checkpoint. Weights-only output, like rft.py.

RECONSTRUCTION. The script that made checkpoints/procai_v3_sft1.pt (logs/sft1.log:
800 steps, loss 1.63 -> 0.90, 372 MB = weights without optimizer state) was never
committed. This is a clean re-implementation of the same kind of job, not a replay:
its hyper-parameters are sensible defaults, and nothing here has been checked
against the sft1 numbers.

Usage:
  .venv/bin/python sft.py --data data/reasoning.jsonl --out checkpoints/procai_v3_sft2.pt
"""
import argparse
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

import torch
import torch.nn.functional as F

from procai.bpe import BPETokenizer
from procai.torch_model import model_from_ckpt

PAD = 0  # padding id for ragged docs; masked out of the loss


def doc_stream(path, buf=10_000, seed=0):
    """Endless shuffled stream of docs from a (possibly multi-GB) jsonl.

    A shuffle buffer instead of loading the file: the reasoning corpus is 2.3 GB.
    Re-opens the file when it runs out, so --steps is never limited by corpus size.
    """
    rng = random.Random(seed)
    pool = []
    while True:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                pool.append(json.loads(line)["text"])
                if len(pool) >= buf:
                    rng.shuffle(pool)
                    while pool:
                        yield pool.pop()
        rng.shuffle(pool)
        while pool:
            yield pool.pop()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="jsonl, one {\"text\": ...} per line")
    ap.add_argument("--ckpt", default="checkpoints/procai_v3.pt")
    ap.add_argument("--tok_path", default="checkpoints/bpe_v3_12000.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seqlen", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup", type=int, default=40)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true",
                    help="allow --out to overwrite an existing checkpoint")
    args = ap.parse_args()
    for p, flag in ((args.data, "--data"), (args.ckpt, "--ckpt")):
        if not os.path.exists(p):
            raise SystemExit(f"{p} not found ({flag} is local-only, see docs/TRAINING.md Data and weights)")

    if os.path.exists(args.out) and not args.force:
        raise SystemExit(f"{args.out} already exists - pick a new --out or pass --force")
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    tok = BPETokenizer.load(args.tok_path)
    model, ck = model_from_ckpt(args.ckpt, map_location=args.device)
    vocab = model.E.num_embeddings
    if tok.vocab_size != vocab:
        raise SystemExit(f"tokenizer vocab {tok.vocab_size} != ckpt vocab {vocab}")
    model.train()
    model.ckpt_blocks = True  # activation checkpointing: batch 8 x 512 fits an 8 GB card
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)  # reconstruction default; v3 train used fused AdamW wd 0.01
    print(f"base step={ck.get('step')}, params={model.n_params()/1e6:.1f}M on {args.device}, "
          f"{args.steps} steps x {args.batch} x {args.seqlen}", flush=True)

    docs = doc_stream(args.data, seed=args.seed)
    dev_type = "cuda" if args.device.startswith("cuda") else "cpu"
    t0, run, n = time.time(), 0.0, 0
    for step in range(args.steps):
        for g in opt.param_groups:
            g["lr"] = args.lr * min(1.0, (step + 1) / max(1, args.warmup))
        seqs = []
        while len(seqs) < args.batch:
            ids = tok.encode(next(docs))[:args.seqlen + 1]
            if len(ids) >= 8:  # skip stubs: nothing to learn from
                seqs.append(ids)
        mx = max(map(len, seqs))
        b = torch.tensor([s + [PAD] * (mx - len(s)) for s in seqs],
                         dtype=torch.long, device=args.device)
        tgt = b[:, 1:].masked_fill(b[:, 1:] == PAD, -100)
        with torch.autocast(dev_type, dtype=torch.bfloat16, enabled=dev_type == "cuda"):
            logits = model(b[:, :-1])
        loss = F.cross_entropy(logits.float().reshape(-1, vocab), tgt.reshape(-1),
                               ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        run += loss.item()
        n += 1
        if step % args.log_every == 0:
            print(f"sft {step}/{args.steps} loss={run/n:.3f} ({time.time()-t0:.0f}s)", flush=True)
            run, n = 0.0, 0

    tmp = args.out + ".tmp"
    torch.save({"sd": {k: v.cpu() for k, v in model.state_dict().items()},
                "cfg": ck["cfg"], "step": ck.get("step"), "sft_steps": args.steps}, tmp)
    os.replace(tmp, args.out)
    print(f"SFT DONE -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
