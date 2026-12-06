"""Work-mode scratchpad eval: least-significant-column-first traces, longer budget.

Format (see make_synth.gen_trace): `What is 4827 + 3956? Work:` ->
`7+6+0=13 2+5+1=8 8+9+0=17 4+3+1=8 Answer: 8783` (add: da+db+carry=total,
carry implicit); sub e.g. `4-7-0=7 ... Answer: 367` (diff mod 10, borrow
implicit). Training never sees 4+ digit operands, so tadd4/5/6 (+tsub4) test
length generalisation. Scored by the number after `Answer:` (fallback: last
number; spaces/commas between digits ignored), 128 generated tokens.

Explicit non-prediction: direct-mode add4 (eval_arith.py, `Answer:` with
4-digit operands) is expected to stay ~0 even if Work mode generalises.

  PYTHONPATH=src .venv/bin/python scripts/eval_scratch.py --ckpt checkpoints/x.pt --device cpu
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

TIERS = {"tadd2": lambda r: ms._trace_add(r, 99), "tadd3": lambda r: ms._trace_add(r, 999),
         # tsub2/3 MUST go through _until like tadd: unfiltered draws overlap the
         # 16k-row training set 39-49/100 (P1: pilot tsub2 39/100 was memorisation)
         "tsub2": lambda r: ms._trace_sub(r, 99), "tsub3": lambda r: ms._trace_sub(r, 999)}


def _tadd(rng, lo, hi):
    a, b = rng.randint(lo, hi), rng.randint(lo, hi)
    return ("t+", (a, b)), ms._trace_add_text(a, b)


def _tsub(rng, lo, hi):
    a, b = rng.randint(lo, hi), rng.randint(lo, hi)
    a, b = max(a, b), min(a, b)
    return ("t-", (a, b)), ms._trace_sub_text(a, b)


OOD = {"tadd4": lambda r: _tadd(r, 1000, 9999), "tadd5": lambda r: _tadd(r, 10000, 99999),
       "tadd6": lambda r: _tadd(r, 100000, 999999),
       "tsub4": lambda r: _tsub(r, 1000, 9999)}  # 4-digit never trains: unfiltered is clean


def score_work(raw):
    """Number after `Answer:`, fallback last number; spaces/commas between digits ignored."""
    norm = re.sub(r"(?<=\d)[ ,](?=\d)", "", raw)
    m = re.search(r"Answer:\s*(\d+)", norm)
    if m:
        return m.group(1)
    ms_ = re.findall(r"\d+", norm)
    return ms_[-1] if ms_ else None


@torch.no_grad()
def work_answer(model, tok, prompt, dev, n=128):
    ids = tok.encode(prompt)
    new = []
    for _ in range(n):
        x = torch.tensor([(ids + new)[-1024:]], device=dev)
        new.append(int(model(x)[0, -1].argmax()))
    raw = tok.decode(new)
    return score_work(raw), raw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/procai_v3.pt")
    ap.add_argument("--tok_path", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--per_tier", type=int, default=100)
    ap.add_argument("--show", type=int, default=2)
    args = ap.parse_args()
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if not os.path.exists(args.ckpt):
        raise SystemExit(f"{args.ckpt} not found")
    model, ck = model_from_ckpt(args.ckpt, map_location=args.device)
    tok = resolve_tokenizer(model, args.tok_path)
    print(f"ckpt {args.ckpt} step={ck.get('step')} tokenizer {args.tok_path or 'embedded'}")
    rng = random.Random(12345)
    ms.MODE = "test"
    for name, fn in list(TIERS.items()) + list(OOD.items()):
        ok, shown = 0, 0
        for _ in range(args.per_tier):
            p, full = ms._until(rng, fn) if name in TIERS else fn(rng)[1]
            want = full.split("Answer:")[-1].strip().replace(" ", "").replace(",", "")
            got, raw = work_answer(model, tok, p, args.device)
            ok += got == want
            if got != want and shown < args.show:
                print(f"    {name}: {p[8:-7]!r} -> {raw.strip()[:60]!r} (want {want})")
                shown += 1
        print(f"{name:8s} {ok:3d}/{args.per_tier}")


if __name__ == "__main__":
    main()
