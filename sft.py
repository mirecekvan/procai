"""Supervised fine-tune: plain next-token loss on a jsonl of {"text": ...} docs,
starting from a pretrained checkpoint. Weights-only output, like rft.py.

Teacher traces (scripts/make_teacher_traces.py) carry an optional "prefix"
(the prompt): its tokens are masked out of the loss, so the gradient comes
from the trace + answer only - the same answer-only principle as the
-(id+1) convention in train_torch.py micro_loss. Plain {"text"} rows train
as before (no masking).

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


def doc_stream(path, buf=10_000, seed=0, weight_hard=True):
    """Endless shuffled stream of doc dicts from a (possibly multi-GB) jsonl.

    A shuffle buffer instead of loading the file: the reasoning corpus is 2.3 GB.
    Re-opens the file when it runs out, so --steps is never limited by corpus size.
    Yields {"text", "prefix" (optional), "pass_rate" (optional)} dicts.
    weight_hard: teacher-trace rows with pass_rate in (0, 0.5] (hard but learnable)
    enter the buffer twice, i.e. ~2x oversampled.
    """
    rng = random.Random(seed)
    pool = []

    def feed(rec):
        pool.append(rec)
        pr = rec.get("pass_rate")
        if weight_hard and isinstance(pr, (int, float)) and 0 < pr <= 0.5:
            pool.append(rec)

    while True:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                feed(json.loads(line))
                if len(pool) >= buf:
                    rng.shuffle(pool)
                    while pool:
                        yield pool.pop()
        rng.shuffle(pool)
        while pool:
            yield pool.pop()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="jsonl, one {\"text\": ...} per line "
                    "(\"prefix\"/\"pass_rate\" optional, see scripts/make_teacher_traces.py)")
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
    ap.add_argument("--save_every", type=int, default=0,
                    help="snapshot to OUT.s<step> every N steps (0 = final only; "
                         "no optimizer state, resume warm-starts)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--weight_hard", dest="weight_hard", action="store_true", default=True,
                    help="oversample 2x teacher traces with pass_rate in (0, 0.5] (default: on)")
    ap.add_argument("--no_weight_hard", dest="weight_hard", action="store_false",
                    help="disable hard-trace oversampling")
    ap.add_argument("--force", action="store_true",
                    help="allow --out to overwrite an existing checkpoint")
    ap.add_argument("--compile", action="store_true",
                    help="torch.compile the model (dynamic=True: SFT batches vary "
                         "in length, so static shapes would recompile every step; "
                         "expect ~1.1-1.3x, one warmup cost)")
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
    raw_model = model  # state_dict always via raw (compile adds _orig_mod. prefix)
    dev_type = "cuda" if args.device.startswith("cuda") else "cpu"
    if args.compile:
        print("compiling model (dynamic=True, one warmup)...", flush=True)
        t0c = time.time()
        model = torch.compile(raw_model, dynamic=True)
        with torch.autocast(dev_type, dtype=torch.bfloat16, enabled=dev_type == "cuda"):
            _d = torch.zeros(1, 64, dtype=torch.long, device=args.device)
            with torch.no_grad():
                model(_d)
        print(f"  compiled in {time.time()-t0c:.0f}s", flush=True)
    try:  # fused AdamW: same math, ~2.4x faster opt step (falls back on CPU-only builds)
        opt = torch.optim.AdamW(raw_model.parameters(), lr=args.lr, weight_decay=0.0, fused=True)
    except Exception:
        opt = torch.optim.AdamW(raw_model.parameters(), lr=args.lr, weight_decay=0.0)  # reconstruction default; v3 train used fused AdamW wd 0.01
    print(f"base step={ck.get('step')}, params={model.n_params()/1e6:.1f}M on {args.device}, "
          f"{args.steps} steps x {args.batch} x {args.seqlen}", flush=True)

    docs = doc_stream(args.data, seed=args.seed, weight_hard=args.weight_hard)
    t0, run, n, gmax = time.time(), 0.0, 0, 0.0
    for step in range(args.steps):
        for g in opt.param_groups:
            g["lr"] = args.lr * min(1.0, (step + 1) / max(1, args.warmup))
        seqs = []
        while len(seqs) < args.batch:
            rec = next(docs)
            text = rec["text"]
            ids = tok.encode(text)[:args.seqlen + 1]
            if len(ids) >= 8:  # skip stubs: nothing to learn from
                prefix = rec.get("prefix") or ""
                # answer-only loss: no gradient on prompt tokens, only on the
                # trace + answer (mirror of train_torch.py's -(id+1) masking)
                plen = len(tok.encode(prefix)) if prefix and text.startswith(prefix) else 0
                seqs.append((ids, min(plen, len(ids) - 1)))
        mx = max(len(s) for s, _ in seqs)
        b = torch.tensor([s + [PAD] * (mx - len(s)) for s, _ in seqs],
                         dtype=torch.long, device=args.device)
        tgt = b[:, 1:].masked_fill(b[:, 1:] == PAD, -100)
        for i, (_, plen) in enumerate(seqs):
            if plen > 1:  # tgt[j] predicts ids[j+1]: prompt ids [0, plen) <- first plen-1 targets
                tgt[i, :plen - 1] = -100
        with torch.autocast(dev_type, dtype=torch.bfloat16, enabled=dev_type == "cuda"):
            logits = model(b[:, :-1])
        loss = F.cross_entropy(logits.float().reshape(-1, vocab), tgt.reshape(-1),
                               ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gmax = max(gmax, float(torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)))
        opt.step()
        run += loss.item()
        n += 1
        if step % args.log_every == 0:
            print(f"sft {step}/{args.steps} loss={run/n:.3f} gnorm={gmax:.2f} ({time.time()-t0:.0f}s)", flush=True)
            run, n, gmax = 0.0, 0, 0.0
        if args.save_every and (step + 1) % args.save_every == 0:
            snap = f"{args.out}.s{step + 1}"
            torch.save({"sd": {k: v.cpu() for k, v in raw_model.state_dict().items()},
                        "cfg": ck["cfg"], "step": ck.get("step"), "sft_steps": step + 1,
                        "tok": os.path.basename(args.tok_path)}, snap)
            print(f"sft snapshot -> {snap}", flush=True)

    tmp = args.out + ".tmp"
    torch.save({"sd": {k: v.cpu() for k, v in raw_model.state_dict().items()},
                "cfg": ck["cfg"], "step": ck.get("step"), "sft_steps": args.steps,
                "tok": os.path.basename(args.tok_path)}, tmp)
    os.replace(tmp, args.out)
    print(f"SFT DONE -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
