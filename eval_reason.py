"""Reasoning eval: verifiable tasks (arithmetic, facts, sequences, commonsense).
Usage:
  .venv/bin/python eval_reason.py --ckpt release/procai_v3_1_bf16.pt --device cpu  # 36/53, FIRST 34/53
  .venv/bin/python eval_reason.py [--ckpt X.pt] [--tok_path Y.json]
  .venv/bin/python eval_reason.py --history        # score table over time
Every run appends to logs/eval_history.jsonl -> progress is tracked forever.
"""
import argparse
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

import torch

TASKS = [
    # (prompt, check-substring-lower OR regex, kind)
    ("What is 17 + 25? Answer:", "42", "arith"),
    ("What is 100 - 37? Answer:", "63", "arith"),
    ("What is 12 times 8? Answer:", "96", "arith"),
    ("What is 144 divided by 12? Answer:", "12", "arith"),
    ("What is 15 + 27 + 8? Answer:", "50", "arith"),
    ("What is 9 times 7? Answer:", "63", "arith"),
    ("What is 50 divided by 5? Answer:", "10", "arith"),
    ("What is 200 - 75? Answer:", "125", "arith"),
    ("Anna has 3 apples. She buys 4 more. How many apples? Answer:", "7", "arith2"),
    ("A box has 5 red and 3 blue balls. Total? Answer:", "8", "arith2"),
    ("Tom read 10 pages on Monday and 15 on Tuesday. Total? Answer:", "25", "arith2"),
    ("What is 7 + 8 + 5? Answer:", "20", "arith2"),
    ("Two dozen eggs is how many? Answer:", "24", "arith2"),
    ("A spider has 8 legs. Two spiders have how many? Answer:", "16", "arith2"),
    ("The capital of France is", "paris", "fact"),
    ("The capital of Germany is", "berlin", "fact"),
    ("Water boils at 100 degrees", "celsius", "fact"),
    ("The largest planet in our solar system is", "jupiter", "fact"),
    ("The chemical symbol for water is", "h2o", "fact"),
    ("The chemical symbol for gold is", "au", "fact"),
    ("Shakespeare wrote Romeo and", "juliet", "fact"),
    ("The opposite of hot is", "cold", "fact"),
    ("The opposite of day is", "night", "fact"),
    ("The sun rises in the", "east", "fact"),
    ("The tallest mountain on Earth is Mount", "everest", "fact"),
    ("The planet closest to the Sun is", "mercury", "fact"),
    ("Humans need to breathe in", "oxygen", "fact"),
    ("A year has how many months? Answer:", "12", "fact"),
    ("2, 4, 6, 8, 10,", "12", "seq"),
    ("1, 1, 2, 3, 5, 8,", "13", "seq"),
    ("10, 20, 30, 40,", "50", "seq"),
    ("5, 4, 3, 2,", "1", "seq"),
    ("3, 6, 9, 12,", "15", "seq"),
    ("100, 90, 80,", "70", "seq"),
    ("Monday, Tuesday, Wednesday,", "thursday", "seq"),
    ("January, February, March,", "april", "seq"),
    ("one, two, three,", "four", "seq"),
    ("Red, orange, yellow, green, blue,", "indigo", "seq"),
    ("Fire is", "hot", "common"),
    ("Ice is", "cold", "common"),
    ("The sky is", "blue", "common"),
    ("Sugar tastes", "sweet", "common"),
    ("A bird can", "fly", "common"),
    ("A place where books are kept is a", "library", "common"),
    ("Birds build their homes called", "nests", "common"),
    # recall: exact retrieval from context (known weak spot of pure recurrence)
    ("Meeting notes: apples, chairs, rivers, drums, lanterns. The third item was",
     "rivers", "recall"),
    ("Meeting notes: apples, chairs, rivers, drums, lanterns. The last item was",
     "lanterns", "recall"),
    ("Remember this number: 84721. The number was", "84721", "recall"),
    ("Lisa put the keys in the drawer. Tom moved them to the shelf. The keys are now on the",
     "shelf", "recall"),
    ("The red box contains a marble. The blue box contains a button. The red box contains a",
     "marble", "recall"),
    ("Anna is taller than Ben. Ben is taller than Carl. The shortest is", "carl", "recall"),
    ("On Monday it rained. On Tuesday it snowed. On Wednesday it was sunny. Tuesday was",
     "snow", "recall"),
    ("The password is blue tiger seven. The password is blue tiger", "seven", "recall"),
]


@torch.no_grad()
def greedy_continue(model, tok, prompt, n=12, ctx=128):
    from procai.torch_model import model_device
    dev = model_device(model)
    out = tok.encode(prompt)
    n0 = len(out)
    for _ in range(n):
        w = torch.tensor([out[-ctx:]], dtype=torch.long, device=dev)
        out.append(int(model(w)[0, -1].argmax()))
    # decode only the NEW ids. decode(out)[len(prompt):] was off by one: the tokenizer
    # adds a leading space, so the last character of the prompt leaked into the answer
    return tok.decode(out[n0:])


def hit_strict(want, cont):
    """Word-boundary match. The tracked score is a plain substring test, so
    "7" is hit by "17"/"70", "1" by any "10", "au" by "because". Numbers and
    <=3-char answers must stand alone; longer words only need a clean start
    (so "snow" still counts "snowed"). Reported next to the legacy score, never
    instead of it: eval_history.jsonl stays comparable."""
    c = cont.lower()
    tail = r"(?![a-z0-9])" if (want.isdigit() or len(want) <= 3) else ""
    return re.search(r"(?<![a-z0-9])" + re.escape(want.lower()) + tail, c) is not None


def hit_first(want, cont):
    """The FIRST answer the model writes must be the expected one. This is the honest score:
    the other two accept the answer anywhere in 12 tokens, so a model that echoes the question
    ("144 / 12 =" for 144 / 12) or lists numbers ("10, 11, 12, ...") can pass by luck.
    Numbers: the first number in the continuation. Words: the first word (a longer expected
    word may be followed by a suffix: snow -> snowy)."""
    c, w = cont.lower(), want.lower()
    if re.fullmatch(r"\d+", w):
        m = re.search(r"\d+", c)
        return bool(m) and m.group(0) == w
    m = re.search(r"[a-z0-9]+", c)
    if not m:
        return False
    return m.group(0) == w or (len(w) > 3 and m.group(0).startswith(w))


HISTORY = "logs/eval_history.jsonl"


def show_history():
    if not os.path.exists(HISTORY):
        print("no history yet")
        return
    print(f"{'time':16s} {'step':>6s} {'score':>7s}  kinds")
    for line in open(HISTORY):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        kinds = " ".join(f"{k}={v[0]}/{v[1]}" for k, v in sorted(r.get("by_kind", {}).items()))
        print(f"{r.get('ts','?'):16s} {r.get('step',0):>6d} "
              f"{r.get('hits',0):>3d}/{r.get('total',0):<3d}  {kinds}  {r.get('ckpt','')}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/procai_v3.pt")
    ap.add_argument("--tok_path", default=None,
                    help="BPE vocab (default: embedded in release ckpt, else v3)")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--dtype", default="fp32", choices=["auto", "fp32", "bf16", "int8"],
                    help="fp32 is what tracked v3 numbers use (v3.1 bf16 matches at 36/53); auto = bf16 on cuda")
    ap.add_argument("--device", default="cpu", choices=["auto", "cpu", "cuda"],
                    help="cuda only makes this benchmark ~3x faster to run (30s -> 11s); the "
                         "score is the same (greedy, no sampling)")
    ap.add_argument("--history", action="store_true", help="print score table and exit")
    ap.add_argument("--no_log", action="store_true", help="do not append to logs/eval_history.jsonl")
    args = ap.parse_args()

    if args.history:
        show_history()
        return
    if not os.path.exists(args.ckpt):
        raise SystemExit(f"{args.ckpt} not found - download the release (README Quickstart) "
                         f"or pass --ckpt to a local training checkpoint")

    torch.set_num_threads(os.cpu_count() or 16)
    torch.set_num_interop_threads(1)
    from procai.bpe import resolve_tokenizer
    from procai.torch_model import apply_dtype, model_from_ckpt
    dev = args.device
    if dev == "auto":
        dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, ck = model_from_ckpt(args.ckpt, map_location=dev)
    tok = resolve_tokenizer(model, args.tok_path)
    model = apply_dtype(model, args.dtype)
    print(f"ckpt step={ck.get('step')} cfg={ck['cfg']} device={dev} dtype={args.dtype}")

    t0 = time.time()
    hits, strict_hits, first_hits, total, by_kind = 0, 0, 0, 0, {}
    for prompt, want, kind in TASKS:
        cont = greedy_continue(model, tok, prompt, n=args.n)
        ok = want.lower() in cont.lower()
        ok_s = hit_strict(want, cont)
        hits += ok
        strict_hits += ok_s
        first_hits += hit_first(want, cont)
        total += 1
        k = by_kind.setdefault(kind, [0, 0])
        k[0] += ok
        k[1] += 1
        mark = "OK" if ok_s else ("~~" if ok else "--")  # ~~ = substring hit only
        print(f"  [{mark}] {prompt!r:60s} -> {cont[:60]!r}")
    print(f"SCORE {hits}/{total} ({time.time()-t0:.0f}s) " +
          " ".join(f"{k}={v[0]}/{v[1]}" for k, v in by_kind.items()))
    print(f"STRICT {strict_hits}/{total} (word-boundary; ~~ rows above are substring-only hits)")
    print(f"FIRST {first_hits}/{total} (the first number/word written is the answer: no echo, no lists)")
    if args.no_log:
        return
    os.makedirs(os.path.dirname(HISTORY) or ".", exist_ok=True)
    rec = {"ts": time.strftime("%Y-%m-%d %H:%M"), "ckpt": args.ckpt,
           "step": ck.get("step"), "cfg": list(ck["cfg"]),
           "hits": hits, "strict_hits": strict_hits, "first_hits": first_hits, "total": total,
           "by_kind": {k: list(v) for k, v in by_kind.items()}}
    with open(HISTORY, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"logged -> {HISTORY}")


if __name__ == "__main__":
    main()
