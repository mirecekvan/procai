"""RFT loop: generate K solutions per verifiable problem (v3 base, GPU),
keep only checker-correct traces, train on those. Post-training phase 1.
Verdict: starved (GSM8K pass@4 3.5%), round 1 scored 17/53, one below base - see docs/STATUS.md, ideas #10.

RIFT mode (--rift): keep ALL k samples with signed rewards (+1 correct / -0.2
wrong) and train the RIFT loss (Liu et al. 2601.09253, Eq.5): CE on positives,
LINEAR probability penalty on negatives (-r * mean_t p(y_t), bounded, no
log-explosion). Positives may come from a teacher file (--pos_in: VOPD traces
as D+, self-samples as D-) - with a 3.5% yield almost no problem is mixed, and
Table 4 of the paper says mixed problems drive the gains.

Usage:
  .venv/bin/python rft.py --problems 200 --k 4 --rounds 1   # pilot
  .venv/bin/python rft.py --problems 2000 --k 8 --rounds 3  # full
  .venv/bin/python rft.py --rift --problems 200 --k 16 --pos_in data/teacher_ds_v4.jsonl --lr 5e-6  # RIFT pilot
Checkers: GSM8K-style #### answers (exact int match after normalization).
"""
import argparse
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts"))

import numpy as onp
import torch
import torch.nn.functional as F

from make_teacher_traces import check_trace as ledger_check, v3_prompt
from eval_ledger import first_terminal  # rft labeling matches eval (FIRST #### wins)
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
    ap.add_argument("--rift", action="store_true",
                    help="RIFT mode: train on all k samples with signed rewards "
                         "(+1/-0.2), linear prob penalty on negatives (2601.09253 Eq.5)")
    ap.add_argument("--r_neg", type=float, default=-0.2,
                    help="RIFT only: reward for incorrect traces (paper: robust in [-0.8,-0.2])")
    ap.add_argument("--pos_in", default=None,
                    help="RIFT only: teacher traces jsonl as D+ ({text,prefix} rows); "
                         "self-samples become D- (fixes the 3.5%%-yield all-negative collapse)")
    ap.add_argument("--ledger", action="store_true",
                    help="LEDGER-mode generation (v3 prompt shape, #### checker, n=256). "
                         "Required when D+ are LEDGER traces: D- must share the format, "
                         "else RIFT learns shape preference, not correctness.")
    ap.add_argument("--prompts_in", default=None,
                    help="teacher jsonl: reuse its unique numeric prefixes+wants, so D- "
                         "are paired per-prompt with teacher D+ (skips abstention/span rows)")
    ap.add_argument("--gen_n", type=int, default=None,
                    help="generation length (default 150 direct, 256 LEDGER)")
    ap.add_argument("--seed", type=int, default=0, help="train-shuffle seed")
    ap.add_argument("--compile", action="store_true",
                    help="torch.compile the model (dynamic=True: batches vary in "
                         "length; expect ~1.1-1.3x, one warmup cost)")
    args = ap.parse_args()
    if args.rift and args.r_neg >= 0:
        raise SystemExit(f"--r_neg must be negative (got {args.r_neg}): a positive "
                         f"value teaches the model its failures")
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
    raw_model = model  # state_dict/params always via raw (compile adds _orig_mod.)
    if args.compile:
        print("compiling model (dynamic=True, one warmup)...", flush=True)
        t0c = time.time()
        model = torch.compile(raw_model, dynamic=True)
        _d = torch.zeros(1, 64, dtype=torch.long, device=args.device)
        with torch.no_grad():
            model(_d)
        print(f"  compiled in {time.time()-t0c:.0f}s", flush=True)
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
        print("note: legacy RFT trains prompt tokens too (no prefix mask); "
              "prefer --rift for answer-only loss", flush=True)
        onp.random.seed(args.seed)
        model.train()
        opt = torch.optim.AdamW(raw_model.parameters(), lr=args.lr)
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
        torch.save({"sd": {k: v.cpu() for k, v in raw_model.state_dict().items()},
                    "cfg": ck["cfg"], "step": ck.get("step"),
                    "rft_round": rnd, "tok": os.path.basename(args.tok_path)}, args.out)
        print(f"saved {args.out}", flush=True)
        return True

    def train_rift(samples, rnd):
        """RIFT Eq.5: CE on D+, linear prob penalty on D-. samples: (ids, plen, r)."""
        pos = [(ids, plen) for ids, plen, r in samples if r > 0]
        neg = [(ids, plen) for ids, plen, r in samples if r < 0]
        if not pos or not neg:
            print(f"RIFT needs both signs (pos={len(pos)} neg={len(neg)}), stopping")
            return False
        model.train()
        model.ckpt_blocks = True  # sft.py-proven: this fits batch 8x512 on 8GB
        opt = torch.optim.AdamW(raw_model.parameters(), lr=args.lr)
        onp.random.seed(args.seed)

        def batch_loss(rows):
            bb = [ids[:512] for ids, _ in rows]
            mx = max(len(e) for e in bb)
            b = torch.tensor([e + [PAD] * (mx - len(e)) for e in bb],
                             dtype=torch.long, device=args.device)
            tgt = b[:, 1:].masked_fill(b[:, 1:] == PAD, -100)
            for i, (_, plen) in enumerate(rows):  # answer-only: no loss on prompt
                if plen > 1:
                    tgt[i, :plen - 1] = -100
            logits = model(b[:, :-1])
            keep = tgt != -100
            ce = F.cross_entropy(logits.reshape(-1, vocab), tgt.reshape(-1),
                                 ignore_index=-100, reduction="none").view_as(tgt)
            prob = torch.softmax(logits.float(), -1).gather(
                -1, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1).masked_fill(~keep, 0.0)
            return ce, prob, keep

        for ep in range(args.epochs):
            tot, n = 0.0, 0
            pi = onp.random.permutation(len(pos))
            ni = onp.random.permutation(len(neg))
            nb = max(len(pi), len(ni))
            for i in range(0, nb, 4):  # minority cycles with modulo (never one-sample repeat)
                pb = [pos[pi[(i + k) % len(pi)]] for k in range(4)]
                qb = [neg[ni[(i + k) % len(ni)]] for k in range(4)]
                opt.zero_grad()
                ce, _, kp = batch_loss(pb)  # sequential backwards: peak = 1 graph
                lp = ce.sum() / kp.sum().clamp(min=1)
                lp.backward()
                del ce
                _, pr, kq = batch_loss(qb)
                ln = -args.r_neg * pr.sum() / kq.sum().clamp(min=1)
                ln.backward()
                del pr
                opt.step()
                tot += float(lp) + float(ln)
                n += 1
            print(f"round {rnd} ep {ep}: rift_loss={tot/max(1,n):.4f} "
                  f"(pos={len(pos)} neg={len(neg)})", flush=True)
        torch.save({"sd": {k: v.cpu() for k, v in raw_model.state_dict().items()},
                    "cfg": ck["cfg"], "step": ck.get("step"),
                    "rft_round": rnd, "rift": True, "tok": os.path.basename(args.tok_path)}, args.out)
        print(f"saved {args.out}", flush=True)
        return True

    def to_sample(text, prefix, r):
        ids = tok.encode(text)[:512]
        plen = len(tok.encode(prefix)) if prefix and text.startswith(prefix) else 0
        return (ids, min(plen, len(ids) - 1), r) if len(ids) >= 8 else None

    if args.traces_in:
        rows = []
        for path in args.traces_in.split(","):
            with open(path) as f:
                rows += [json.loads(line) for line in f if line.strip()]
        if args.rift:
            samples = [s for r in rows
                       for s in [to_sample(r["text"], r.get("prefix", ""),
                                            r.get("r", 1.0))] if s]
            print(f"loaded {len(samples)} reward traces from {args.traces_in}", flush=True)
            for rnd in range(args.rounds):
                if not train_rift(samples, rnd):
                    return
            return
        kept = [r["text"] for r in rows]
        print(f"loaded {len(kept)} traces from {args.traces_in}", flush=True)
        for rnd in range(args.rounds):
            if not train_on_traces(kept, rnd):
                return
        return

    pos_samples = []
    if args.pos_in:  # teacher positives as D+ (RIFT needs mixed signs; yield is 3.5%)
        n_skip = 0
        for line in open(args.pos_in):
            r = json.loads(line)
            trace = r["text"][len(r.get("prefix", "")):]
            if gold_answer(trace) is None:  # numeric-only: abstention/entail D+ with
                n_skip += 1                 # numeric-only D- would teach shape, not truth
                continue
            s = to_sample(r["text"], r.get("prefix", ""), 1.0)
            if s:
                pos_samples.append(s)
        print(f"loaded {len(pos_samples)} teacher positives from {args.pos_in} "
              f"(skipped {n_skip} non-numeric)", flush=True)

    gen_n = args.gen_n or (256 if args.ledger else 150)
    if args.prompts_in:  # paired per-prompt D-: unique numeric prefixes+wants
        tasks, seen = [], set()
        for line in open(args.prompts_in):
            r = json.loads(line)
            p = r["prefix"]
            if p in seen:
                continue
            seen.add(p)
            w = gold_answer(r["text"][len(p):])
            if w is None:  # abstention/span rows: not RIFT-math material
                continue
            tasks.append((p, w))
        print(f"loaded {len(tasks)} unique numeric prompts from {args.prompts_in}", flush=True)
    else:
        tasks = []
        for d in pool:
            want = gold_answer(d["answer"])
            if want is None:
                continue
            q = d["question"].strip()
            prompt = v3_prompt(q) if args.ledger else q + "\nAnswer: "
            tasks.append((prompt, want))

    for rnd in range(args.rounds):
        kept, samples = [], list(pos_samples)
        t0 = time.time()
        model.eval()
        for di, (prompt, want) in enumerate(tasks):
            # k samples of ONE prompt in one batched decode. The streaming
            # state is [B,...] at every layer, so k streams cost a single read
            # of the weights per step instead of k - exact, no quality change.
            # The old early-break almost never fired anyway (yield is 3.5%), so
            # this is a straight ~k x on the loop's dominant cost.
            torch.manual_seed(rnd * 100000 + di * 100)
            with torch.no_grad():
                conts = generate_batched(model, tok, prompt, k=args.k, n=gen_n,
                                         temp=0.8, top_k=40)
            if args.rift:  # all k samples with signed rewards, no early break
                for cont in conts:
                    body = cont[len(prompt):]
                    if args.ledger:  # FIRST-#### labeling, same as eval_ledger
                        good = ledger_check(first_terminal(body), want)
                    else:
                        good = gold_answer(body) == want
                    s = to_sample(prompt + body, prompt, 1.0 if good else args.r_neg)
                    if s:
                        samples.append(s)
            else:
                for cont in conts:          # first correct one wins, as before
                    body = cont[len(prompt):]
                    if args.ledger:
                        good = ledger_check(first_terminal(body), want)
                    else:
                        good = gold_answer(body) == want
                    if good:
                        kept.append(prompt + body)
                        break
            if (di + 1) % 50 == 0:
                n = len(samples) if args.rift else len(kept)
                print(f"round {rnd}: gen {di+1}/{len(tasks)} kept={n} "
                      f"({time.time()-t0:.0f}s)", flush=True)
        if args.rift:
            np = sum(1 for _, _, r in samples if r > 0)
            print(f"round {rnd}: {len(samples)} samples ({np} pos, {len(samples)-np} neg)",
                  flush=True)
        else:
            print(f"round {rnd}: kept {len(kept)}/{len(tasks)} correct traces", flush=True)
        if args.traces_out:
            with open(args.traces_out, "a") as f:
                if args.rift:
                    for ids, plen, r in samples:
                        f.write(json.dumps({"text": tok.decode(ids), "prefix": tok.decode(ids[:plen]),
                                            "r": r}) + "\n")
                    print(f"appended {len(samples)} reward traces -> {args.traces_out}", flush=True)
                else:
                    for t in kept:
                        f.write(json.dumps({"text": t}) + "\n")
                    print(f"appended {len(kept)} traces -> {args.traces_out}", flush=True)
            return
        if args.rift:
            if not train_rift(samples, rnd):
                return
        elif not train_on_traces(kept, rnd):
            return


if __name__ == "__main__":
    main()
