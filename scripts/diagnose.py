"""Why does a 93M model fail the 53 simple tasks? Separate the possible causes.

  A. decode offset      does the eval hand the checker the prompt's last character?
  B. knowledge          does the model PREFER the right answer when it is ranked
                        against other answers (log-prob), even if greedy decoding
                        never writes it?
  C. format             does a few-shot prefix (3 solved examples of the same kind,
                        taken from OTHER tasks) fix greedy decoding?
  D. arithmetic         a separate probe, 2-digit +/-, few-shot: can it compute at all?
  E. tokenization       how numbers are split (printed once)

Diagnosis only: it reads the 53 tasks, it never trains on them.

  PYTHONPATH=src .venv/bin/python scripts/diagnose.py --ckpt checkpoints/procai_v3.pt
"""
import argparse
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import torch

from eval_reason import TASKS, hit_strict
from procai.bpe import BPETokenizer
from procai.torch_model import model_from_ckpt

# surface form of an expected answer when it is shown as a demonstration
PROPER = {"paris": "Paris", "berlin": "Berlin", "celsius": "Celsius", "jupiter": "Jupiter",
          "h2o": "H2O", "au": "Au", "juliet": "Juliet", "everest": "Everest",
          "mercury": "Mercury", "thursday": "Thursday", "april": "April", "carl": "Carl"}


def surface(w):
    return PROPER.get(w, w)


@torch.no_grad()
def logprob(model, tok, prompt, cand, dev):
    """Sum log P(cand tokens | prompt), cand tokenized as the continuation of prompt."""
    p = tok.encode(prompt)
    full = tok.encode(prompt + " " + cand)
    if full[:len(p)] != p:  # boundary merged differently: fall back to separate encode
        full = p + tok.encode(" " + cand)
    c = full[len(p):]
    x = torch.tensor([full], device=dev)
    lg = model(x[:, :-1])[0].float().log_softmax(-1)
    return float(sum(lg[len(p) - 1 + i, c[i]] for i in range(len(c))))


@torch.no_grad()
def greedy_new(model, tok, prompt, dev, n=12, ctx=1024):
    """Greedy continuation, decoding ONLY the new ids (no prompt echo)."""
    ids = tok.encode(prompt)
    new = []
    for _ in range(n):
        x = torch.tensor([(ids + new)[-ctx:]], device=dev)
        new.append(int(model(x)[0, -1].argmax()))
    return tok.decode(new)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/procai_v3.pt")
    ap.add_argument("--tok_path", default="checkpoints/bpe_v3_12000.json")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--shots", type=int, default=3)
    args = ap.parse_args()
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = args.device
    if not os.path.exists(args.ckpt):
        raise SystemExit(f"{args.ckpt} not found (local training checkpoint; see docs/TRAINING.md)")
    tok = BPETokenizer.load(args.tok_path)
    model, ck = model_from_ckpt(args.ckpt, map_location=dev)
    print(f"ckpt {args.ckpt} step={ck.get('step')}")

    # E. tokenization
    print("\n== E. how numbers are tokenized")
    for s in ["17 + 25 = 42", "144 / 12 = 12", "125", "84721", "2024"]:
        print(f"  {s!r:18s} -> {[tok.decode([i]) for i in tok.encode(s)]}")

    # A. decode offset
    print("\n== A. decode offset in eval_reason.greedy_continue (pre-fix artifact; current code decodes new ids only)")
    p = TASKS[14][0]
    d = tok.decode(tok.encode(p))
    print(f"  prompt {p!r} (len {len(p)}), decode(encode(prompt)) = {d!r} (len {len(d)})")
    print(f"  => decode(out)[len(prompt):] starts with the prompt's last char {d[len(p):len(p)+1]!r}")

    # B. knowledge by ranking
    print("\n== B. knowledge: rank the right answer among same-kind answers (log-prob)")
    kinds = {}
    for pr, w, k in TASKS:
        kinds.setdefault(k, []).append((pr, w))
    by_kind = {}
    for kind, items in kinds.items():
        pool = [surface(w) for _, w in items]
        for pr, w in items:
            cands = set(pool)
            if w.isdigit():  # numbers: add near misses so the pool is not 8 unrelated values
                a = int(w)
                cands |= {str(a + d) for d in (-10, -2, -1, 1, 2, 10) if a + d >= 0}
            gold = surface(w)
            scored = {c: logprob(model, tok, pr, c, dev) for c in cands}
            top = max(scored, key=scored.get)
            ok = top == gold
            r = by_kind.setdefault(kind, [0, 0, 0])
            r[0] += ok
            r[1] += 1
            r[2] += 1.0 / len(cands)
    tot_ok = tot = 0
    for kind, (ok, n, chance) in by_kind.items():
        print(f"  {kind:7s} ranks gold first {ok}/{n}   (chance ~{chance:.1f})")
        tot_ok += ok
        tot += n
    print(f"  ALL     {tot_ok}/{tot}")

    # C. few-shot greedy
    print(f"\n== C. greedy, {args.shots} solved examples of the same kind in front (leave-one-out)")
    rng = random.Random(0)
    base_s = few_s = 0
    per = {}
    for kind, items in kinds.items():
        for pr, w in items:
            others = [(p2, w2) for p2, w2 in items if p2 != pr]
            demo = rng.sample(others, min(args.shots, len(others)))
            prefix = "".join(f"{p2} {surface(w2)}\n\n" for p2, w2 in demo)
            c0 = greedy_new(model, tok, pr, dev)
            c1 = greedy_new(model, tok, prefix + pr, dev)
            a, b = hit_strict(w, c0), hit_strict(w, c1)
            base_s += a
            few_s += b
            r = per.setdefault(kind, [0, 0, 0])
            r[0] += a
            r[1] += b
            r[2] += 1
    for kind, (a, b, n) in per.items():
        print(f"  {kind:7s} zero-shot {a}/{n}  few-shot {b}/{n}")
    print(f"  ALL     zero-shot {base_s}/53  few-shot {few_s}/53   (strict word-boundary, no prompt echo)")

    # D. arithmetic probe, independent of the 53
    print("\n== D. arithmetic probe (few-shot 5, 60 random 2-digit +/-)")
    rng = random.Random(1)
    ok = 0
    for _ in range(60):
        def q():
            a, b = rng.randint(10, 99), rng.randint(10, 99)
            if rng.random() < 0.5:
                return f"What is {a} + {b}? Answer:", str(a + b)
            a, b = max(a, b), min(a, b)
            return f"What is {a} - {b}? Answer:", str(a - b)
        demos = "".join(f"{p} {w}\n\n" for p, w in (q() for _ in range(5)))
        pr, w = q()
        ok += hit_strict(w, greedy_new(model, tok, demos + pr, dev, n=6))
    print(f"  {ok}/60 correct  (chance level is ~0)")


if __name__ == "__main__":
    main()
