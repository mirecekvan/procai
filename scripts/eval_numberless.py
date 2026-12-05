"""Forgetting check that is the same for every checkpoint: loss on val windows that contain NO digit
token. Digit-free text tokenizes identically with the original and the digit-split tokenizer, so base
v3 and a digit-split fine-tune read exactly the same ids. (Comparing a number from another split or
another tokenization, as the first overnight report did, is not a valid forgetting check.)"""
import argparse
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import numpy as onp
import torch
import torch.nn.functional as F

from procai.bpe import BPETokenizer
from procai.torch_model import model_from_ckpt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--val", default="data/train_v3full_bpe_v3_12000_val.npy")
    ap.add_argument("--tok_path", default="checkpoints/bpe_v3_12000.json")
    ap.add_argument("--windows", type=int, default=192)
    ap.add_argument("--seqlen", type=int, default=1024)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if not os.path.exists(args.val):
        raise SystemExit(f"{args.val} not found (local training cache; see docs/TRAINING.md Evaluate)")
    tok = BPETokenizer.load(args.tok_path)
    digit_ids = onp.array([i for i in range(tok.vocab_size) if re.search(r"\d", tok.tok.id_to_token(i) or "")])
    val = onp.load(args.val, mmap_mode="r")
    rng = onp.random.default_rng(999)
    wins = []
    while len(wins) < args.windows:
        s = int(rng.integers(0, len(val) - args.seqlen - 1))
        w = onp.asarray(val[s:s + args.seqlen])
        if not onp.isin(w, digit_ids).any():
            wins.append(w)
    X = torch.tensor(onp.stack(wins), dtype=torch.long)
    print(f"{len(wins)} digit-free windows of {args.seqlen} tokens; {len(digit_ids)} digit-bearing token ids excluded")
    for ck in args.ckpts:
        model, _ = model_from_ckpt(ck, map_location=args.device)
        tot = 0.0
        with torch.no_grad():
            for i in range(0, len(X), 16):
                b = X[i:i + 16].to(args.device)
                tot += F.cross_entropy(model(b[:, :-1]).float().reshape(-1, model.E.num_embeddings),
                                       b[:, 1:].reshape(-1)).item() * len(b)
        print(f"{os.path.basename(ck):26s} loss on digit-free text = {tot / len(X):.4f}")
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
