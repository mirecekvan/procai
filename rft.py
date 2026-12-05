"""RFT loop: generate K solutions per verifiable problem (v3 base, GPU),
keep only checker-correct traces, train on those. Post-training phase 1.
Verdict: starved (GSM8K pass@4 3.5%), round 1 scored 17/53, one below base - see docs/STATUS.md, ideas #10.

Usage:
  .venv/bin/python rft.py --problems 200 --k 4 --rounds 1   # pilot
  .venv/bin/python rft.py --problems 2000 --k 8 --rounds 3  # full
Checkers: GSM8K-style #### answers (exact int match after normalization).
"""
import argparse
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

import numpy as onp
import torch
import torch.nn.functional as F

from procai.bpe import BPETokenizer
from procai.torch_model import model_from_ckpt
from procai.sample import generate_batched


PAD = 0  # padding id for ragged trace batches; masked out of the loss


def gold_answer(a):
    mm = re.search(r"####\s*(-?[\d,.]+)", a)
    return mm.group(1).replace(",", "").strip() if mm else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/procai_v3.pt")
    ap.add_argument("--tok_path", default="checkpoints/bpe_v3_12000.json")
    ap.add_argument("--out", default="checkpoints/procai_v3_rft1.pt")
    ap.add_argument("--problems", type=int, default=200)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--shard", type=int, default=0,
                    help="shard index for parallel generation (with --nshards)")
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--traces_out", default=None,
                    help="write kept traces to jsonl and exit (no training)")
    ap.add_argument("--traces_in", default=None,
                    help="train from traces jsonl files (comma-separated), skip generation")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--force", action="store_true",
                    help="allow --out to overwrite an existing checkpoint")
    args = ap.parse_args()
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"

    if not args.traces_out and os.path.exists(args.out) and not args.force:
        raise SystemExit(f"{args.out} already exists - pass a new --out (the default is "
                         f"the round-1 artifact) or --force to overwrite it")

    from datasets import load_dataset
    torch.set_num_threads(8)
    tok = BPETokenizer.load(args.tok_path)
    model, ck = model_from_ckpt(args.ckpt, map_location=args.device)
    model.to(args.device)
    vocab = model.E.num_embeddings
    print(f"base step={ck.get('step')}, params={model.n_params()/1e6:.1f}M on {args.device}")

    try:
        ds = load_dataset("openai/gsm8k", "main", split="train")
    except Exception as e:
        raise SystemExit(f"need GSM8K from the Hub (pip install datasets + network): {str(e)[:150]}")
    pool = [d for d in ds][:args.problems]
    if args.nshards > 1:
        pool = [d for i, d in enumerate(pool) if i % args.nshards == args.shard]
        print(f"shard {args.shard}/{args.nshards}: {len(pool)} problems", flush=True)

    def train_on_traces(kept, rnd):
        if not kept:
            print("nothing to train on, stopping")
            return False
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
        ids_list = [tok.encode(t)[:512] for t in kept]
        for ep in range(args.epochs):
            tot, n = 0.0, 0
            idx = onp.random.permutation(len(ids_list))
            for i in range(0, len(idx), 4):
                bb = [ids_list[j] for j in idx[i:i + 4]]
                mx = max(len(e) for e in bb)
                b = torch.tensor([e + [PAD] * (mx - len(e)) for e in bb],
                                 dtype=torch.long, device=args.device)
                opt.zero_grad()
                # pad targets are ignored: they used to be scored as real token 0
                tgt = b[:, 1:].masked_fill(b[:, 1:] == PAD, -100)
                loss = F.cross_entropy(model(b[:, :-1]).reshape(-1, vocab),
                                       tgt.reshape(-1), ignore_index=-100)
                loss.backward()
                opt.step()
                tot += loss.item()
                n += 1
            print(f"round {rnd} ep {ep}: loss={tot/max(1,n):.3f}", flush=True)
        torch.save({"sd": {k: v.cpu() for k, v in model.state_dict().items()},
                    "cfg": ck["cfg"], "step": ck.get("step"),
                    "rft_round": rnd}, args.out)
        print(f"saved {args.out}", flush=True)
        return True

    if args.traces_in:
        kept = []
        for path in args.traces_in.split(","):
            with open(path) as f:
                kept += [json.loads(line)["text"] for line in f if line.strip()]
        print(f"loaded {len(kept)} traces from {args.traces_in}", flush=True)
        for rnd in range(args.rounds):
            if not train_on_traces(kept, rnd):
                return
        return

    for rnd in range(args.rounds):
        kept = []
        t0 = time.time()
        model.eval()
        for di, d in enumerate(pool):
            want = gold_answer(d["answer"])
            if want is None:
                continue
            prompt = d["question"].strip() + "\nAnswer: "
            # k samples of ONE prompt in one batched decode. The streaming
            # state is [B,...] at every layer, so k streams cost a single read
            # of the weights per step instead of k - exact, no quality change.
            # The old early-break almost never fired anyway (yield is 3.5%), so
            # this is a straight ~k x on the loop's dominant cost.
            torch.manual_seed(rnd * 100000 + di * 100)
            with torch.no_grad():
                conts = generate_batched(model, tok, prompt, k=args.k, n=150,
                                         temp=0.8, top_k=40)
            for cont in conts:          # first correct one wins, as before
                body = cont[len(prompt):]
                if gold_answer(body) == want:
                    kept.append(prompt + body)
                    break
            if (di + 1) % 50 == 0:
                print(f"round {rnd}: gen {di+1}/{len(pool)} kept={len(kept)} "
                      f"({time.time()-t0:.0f}s)", flush=True)
        print(f"round {rnd}: kept {len(kept)}/{len(pool)} correct traces", flush=True)
        if args.traces_out:
            with open(args.traces_out, "a") as f:
                for t in kept:
                    f.write(json.dumps({"text": t}) + "\n")
            print(f"appended {len(kept)} traces -> {args.traces_out}", flush=True)
            return
        if not train_on_traces(kept, rnd):
            return


if __name__ == "__main__":
    main()
