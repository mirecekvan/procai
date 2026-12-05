"""Does the model COMPUTE, or does it remember/guess? Held-out arithmetic by tier.

Test problems come from the slice of the problem space that scripts/make_synth.py never
generates for training (hash of the operands, MODE="test"), so a correct answer cannot be
a memorised training example. Scored by the FIRST number the model writes: echoing the
question or listing numbers earns nothing. Tiers beyond the trained range (add4/mul beyond
25) measure whether an algorithm was learned rather than a table.

  PYTHONPATH=src .venv/bin/python scripts/eval_arith.py --ckpt release/procai_v3_1_bf16.pt --device cpu  # 253/400 held-out
  (release files embed the tokenizer; training checkpoints need their --tok_path)
"""
import argparse
import os
import random
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

import make_synth as ms
from procai.bpe import resolve_tokenizer
from procai.torch_model import model_from_ckpt


def _add4(rng):  # never trained: 4-digit operands
    a, b = rng.randint(1000, 9999), rng.randint(1000, 9999)
    return ("+", (a, b)), (f"What is {a} + {b}? Answer:", str(a + b))


def _two_step(rng):
    n = ms.pick(rng, ms.NAMES_F + ms.NAMES_M); it = ms.pick(rng, ms.ITEMS)
    a, b = rng.randint(2, 30), rng.randint(1, 20); c = rng.randint(1, a + b)
    return ("w2", a, b, c), (f"{n} has {a} {it}. {ms.pron(n)} buys {b} more and gives away {c}. "
                             f"How many {it} now? Answer:", str(a + b - c))


TIERS = dict(ms.ARITH_TIERS)
TIERS["word2"] = _two_step
OOD = {"add4": _add4}  # no held-out slice needed: nothing of this size is trained


@torch.no_grad()
def first_number(model, tok, prompt, dev, n=10):
    ids = tok.encode(prompt)
    new = []
    for _ in range(n):
        x = torch.tensor([(ids + new)[-1024:]], device=dev)
        new.append(int(model(x)[0, -1].argmax()))
    m = re.search(r"\d+", tok.decode(new).replace(",", ""))
    return m.group(0) if m else None, tok.decode(new)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/procai_v3.pt")
    ap.add_argument("--tok_path", default=None,
                    help="BPE vocab (default: embedded in release ckpt, else v3; pass ..._digits.json for night/stage ckpts)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--per_tier", type=int, default=40)
    ap.add_argument("--show", type=int, default=2, help="failures to print per tier")
    args = ap.parse_args()
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if not os.path.exists(args.ckpt):
        raise SystemExit(f"{args.ckpt} not found - download the release (README Quickstart) "
                         f"or pass --ckpt to a local training checkpoint")
    model, ck = model_from_ckpt(args.ckpt, map_location=args.device)
    tok = resolve_tokenizer(model, args.tok_path)
    print(f"ckpt {args.ckpt} step={ck.get('step')}  tokenizer {args.tok_path or 'embedded'}")
    rng = random.Random(12345)
    tot_ok = tot = 0
    ms.MODE = "test"
    for name, fn in list(TIERS.items()) + list(OOD.items()):
        ok, shown = 0, 0
        for i in range(args.per_tier):
            if name in OOD:
                _, (p, a) = fn(rng)
            else:
                p, a = ms._until(rng, fn)
            got, raw = first_number(model, tok, p, args.device)
            ok += got == a
            if got != a and shown < args.show:
                print(f"    {name}: {p[8:-8]!r} -> {raw.strip()[:24]!r} (want {a})")
                shown += 1
        print(f"{name:8s} {ok:3d}/{args.per_tier}")
        if name not in OOD:
            tot_ok += ok
            tot += args.per_tier
    print(f"HELD-OUT TOTAL (in-range tiers) {tot_ok}/{tot}  = {tot_ok / tot:.0%}")


if __name__ == "__main__":
    main()
