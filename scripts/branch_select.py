"""State-forking best-of-N: prefill once, fork the fixed-size state into N
branches, generate N hypotheses, SELECT (no gold at select time).

Why ProcAI can do this and transformers can't: our whole conversation state is
~MBs (PGLR h + conv buffers + 2x SWA-512 KV), so N branches cost N x MBs; a
transformer would copy GBs of KV cache per branch at long context.

Selection (gold-free, deployable): keep candidates with exactly one #### whose
equations re-execute, rank by virtue then shortest. Reported vs greedy,
majority-vote, and oracle (any-correct = headroom). PoC SUCCESS: oracle >=
greedy +15pp (headroom) AND selection >= greedy +5pp (deployable).

  .venv/bin/python scripts/branch_select.py --ckpt checkpoints/sft_pilot_v3.pt --tok_path checkpoints/bpe_v3_12000_digits.json --device cuda
"""
import argparse
import copy
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

from eval_ledger import first_terminal
from make_teacher_traces import check_trace, equations_ok, gold_answer, norm_num, v3_prompt, virtue_score
from procai.bpe import resolve_tokenizer
from procai.sample import sample_next
from procai.torch_model import model_from_ckpt


def _nbytes(o):
    if torch.is_tensor(o):
        return o.nelement() * o.element_size()
    if isinstance(o, dict):
        return sum(_nbytes(v) for v in o.values())
    if isinstance(o, (list, tuple)):
        return sum(_nbytes(v) for v in o)
    return 0


def state_bytes(states):
    return sum(_nbytes(st) for st in states)


def _clone(o):
    if torch.is_tensor(o):
        return o.clone()
    if isinstance(o, dict):
        return {k: _clone(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_clone(v) for v in o]
    if isinstance(o, tuple):
        return tuple(_clone(v) for v in o)
    return copy.deepcopy(o)


def fork(states):
    return [_clone(st) for st in states]


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/procai_v3.pt")
    ap.add_argument("--tok_path", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--n_gsm", type=int, default=60)
    ap.add_argument("--n_branch", type=int, default=8)
    ap.add_argument("--n_tokens", type=int, default=256)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=777)
    args = ap.parse_args()
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(args.device)
    model, ck = model_from_ckpt(args.ckpt, map_location=args.device)
    model.eval()
    tok = resolve_tokenizer(model, args.tok_path)
    print(f"ckpt {args.ckpt} step={ck.get('step')} branches={args.n_branch}", flush=True)

    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="test")
    idx = random.Random(args.seed + 1).sample(range(len(ds)), args.n_gsm)
    items = [(ds[i]["question"].strip(), gold_answer(ds[i]["answer"])) for i in idx]
    items = [(q, w) for q, w in items if w is not None]

    g_ok = s_ok = v_ok = o_ok = 0
    t0, state_b = time.time(), None
    for qi, (q, want) in enumerate(items):
        ids = torch.tensor([tok.encode(v3_prompt(q))], device=dev)
        logits, st = model.prefill(ids)
        if state_b is None:
            state_b = state_bytes(st)
            print(f"forked state: {state_b/1e6:.2f} MB x{args.n_branch} = "
                  f"{state_b*args.n_branch/1e6:.1f} MB total", flush=True)
        cands = []
        for b in range(args.n_branch):
            torch.manual_seed(args.seed * 1000 + qi * 100 + b)
            st_b, gen = fork(st), []
            lg = logits
            for _ in range(args.n_tokens):
                t = sample_next(lg[0], temp=args.temp, top_k=40)
                gen.append(t)
                lg, st_b = model.forward_step(torch.tensor([t], device=dev), st_b)
            cands.append(tok.decode(gen))
        # greedy on identical items (paired baseline)
        torch.manual_seed(0)
        st_g, gen_g, lg = fork(st), [], logits
        for _ in range(args.n_tokens):
            t = int(torch.argmax(lg[0]))
            gen_g.append(t)
            lg, st_g = model.forward_step(torch.tensor([t], device=dev), st_g)
        grow = tok.decode(gen_g)

        def final(t):
            a = first_terminal(t).strip().splitlines()
            last = a[-1] if a else ""
            g = gold_answer(last)
            return norm_num(g) if g else None

        g_ok += check_trace(first_terminal(grow), want)
        o_ok += any(check_trace(first_terminal(c), want) for c in cands)
        valid = []
        for c in cands:
            a = first_terminal(c)
            if sum(1 for l in a.splitlines() if "####" in l) != 1:
                continue
            if not equations_ok(a):
                continue
            s, _ = virtue_score(a)
            valid.append((s, -len(a), a))
        if valid:
            valid.sort(reverse=True)
            s_ok += check_trace(valid[0][2], want)
        finals = [f for f in (final(c) for c in cands) if f]
        if finals:
            vote = max(set(finals), key=finals.count)
            v_ok += vote == norm_num(want)
        if (qi + 1) % 15 == 0:
            print(f"item {qi+1}/{len(items)} greedy={g_ok} select={s_ok} vote={v_ok} "
                  f"oracle={o_ok} ({time.time()-t0:.0f}s)", flush=True)
    n = len(items)
    print(f"BRANCH greedy={g_ok}/{n} select={s_ok}/{n} vote={v_ok}/{n} oracle={o_ok}/{n}")
    print(f"POC {'SUCCESS' if (o_ok - g_ok) >= 0.15 * n and (s_ok - g_ok) >= 0.05 * n else 'NULL'} "
          f"(need oracle>=+15pp and select>=+5pp vs greedy)")


if __name__ == "__main__":
    main()
