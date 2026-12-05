"""Tokenize synthetic tasks for answer-only loss: data/NAME_train.npy with the question tokens stored as
-(id+1) (context, no loss) and the answer + end-of-example separator as plain ids (see
train_torch.micro_loss). Digit tokenizer. One flat int32 array, examples back to back.

  .venv/bin/python scripts/build_synth_masked.py data/synth_v3.jsonl data/synth_v3
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import numpy as onp

from procai.bpe import BPETokenizer

TOK = "checkpoints/bpe_v3_12000_digits.json"


def main(src, out_prefix, chunk=100_000):
    tok = BPETokenizer.load(TOK)
    sep = tok.encode("\n\n")
    parts, n_ex, n_bad, n_masked, n_total = [], 0, 0, 0, 0
    with open(src) as f:
        while True:
            lines = [json.loads(l) for _, l in zip(range(chunk), f)]
            if not lines:
                break
            full = tok.tok.encode_batch([d["text"] for d in lines])
            pre = tok.tok.encode_batch([d["prefix"] for d in lines])
            for a, p in zip(full, pre):
                ids, k = a.ids, len(p.ids)
                if ids[:k] != p.ids or k >= len(ids):  # prefix tokens must be a true prefix, answer non-empty
                    n_bad += 1
                    continue
                arr = onp.array(ids + sep, dtype=onp.int32)
                arr[:k] = -(arr[:k] + 1)
                parts.append(arr)
                n_ex += 1
                n_masked += k
                n_total += len(arr)
    flat = onp.concatenate(parts)
    onp.save(out_prefix + "_train.npy", flat)
    print(f"{n_ex} examples ({n_bad} dropped: prefix/answer boundary), {n_total} tokens, "
          f"{n_masked / n_total:.0%} context-only -> {out_prefix}_train.npy")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src", help="synthetic jsonl with {text, prefix} (e.g. data/synth_v3.jsonl)")
    ap.add_argument("out_prefix", help="output prefix (writes OUT_train.npy)")
    a = ap.parse_args()
    if not os.path.exists(a.src):
        raise SystemExit(f"{a.src} not found - generate it with scripts/make_synth.py first")
    main(a.src, a.out_prefix)
