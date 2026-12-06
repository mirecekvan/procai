"""Tiny-scale S3 validation: does the Write-Gated Delta Slot cross the window edge?

Task: symbolic pair recall. 8 pairs (k,v) planted at prescribed distances
{32,64,128,256} = 0.5/1/2/4x the SWA-64 window before their queries [Q,k] -> v
(greedy teacher-forced scoring at answer positions). Filler elsewhere. T=320.

Protocol (pilot-faithful): per seed, train a 1-pass base (d=128/4-block,
no mem) 3000 steps, then fork identical-step finetunes (2000): (a) mem-only
(KH-1 style: frozen backbone + fresh slot, aux BCE 1 on fact tokens / 0.02
elsewhere) vs (b) full-model no-mem control. PRIMARY comparison kills on the
strong control; mem-gates-zeroed ablation reported as mechanism check.
8 seeds, pre-registered kills (§ARCH_V4 S3): (i) beyond-window (128+256) gain
< +10pp; (ii) gate collapse (mean g outside [0.05,0.95]) or aux-AUC < 0.7;
(iii) in-window (32+64) drop > 3pp; (iv) gain > 0 on fewer than 6/8 seeds
(KH-1 no-hero-seeds lesson).

Usage:
  CPU smoke: .venv/bin/python scripts/s3_tiny.py --steps 30 --seeds 2 --batch 8 --ft_steps 10
  GPU run:   .venv/bin/python scripts/s3_tiny.py  # 3000 + 2x2000 steps, 8 seeds, ~2-3h
"""

import argparse
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import torch
import torch.nn.functional as F

from procai.torch_model import ProcLMv2

T = 320
QRY = 1
SYM0, NSYM = 4, 24
FIL0 = 68
VOCAB = 512
DIST = [32, 64, 128, 256]
WIN = 64


def gen_sequence(rng):
    """One T-token seq: 8 pairs (2 per distance), queries at the end. Returns
    (ids, answer_pos->gold dict, fact_mask list)."""
    ids = [rng.randrange(FIL0, VOCAB) for _ in range(T)]
    ans, facts = {}, [0] * T
    pairs = [(rng.randrange(SYM0, SYM0 + NSYM), rng.randrange(SYM0, SYM0 + NSYM))
             for _ in range(8)]
    qs = list(range(T - 24, T, 3))  # 8 query slots: [Q,k] + answer at +2
    order = list(range(8))
    rng.shuffle(order)
    for qi, pi in enumerate(order):
        k, v = pairs[pi]
        dist = DIST[qi % 4]
        qpos = qs[qi]
        ppos = qpos - dist
        ids[ppos], ids[ppos + 1] = k, v
        facts[ppos] = facts[ppos + 1] = 1
        ids[qpos], ids[qpos + 1], ids[qpos + 2] = QRY, k, v
        facts[qpos + 1] = 1
        ans[qpos + 2] = v
    return ids, ans, facts


def gen_batch(n, rng):
    out = [gen_sequence(rng) for _ in range(n)]
    return ([r[0] for r in out],
            [{p: g for p, g in r[1].items()} for r in out],
            [r[2] for r in out])


@torch.no_grad()
def evaluate(model, batches, dev, use_mem):
    in_hit = in_n = by_hit = by_n = 0
    model.eval()
    for ids, ans, _ in batches:
        b = torch.tensor(ids, device=dev)
        lg = model.forward_mem(b)[0] if use_mem else model(b)
        pred = lg.argmax(-1).cpu().tolist()
        for bi, gold in enumerate(ans):
            for p, g in gold.items():
                # tier by query slot: DIST was dealt round-robin over slots (shuffle
                # only permutes WHICH pair sits where, not the distance schedule)
                qi = (p - (T - 24)) // 3
                tier_in = DIST[qi % 4] <= WIN
                hit = pred[bi][p - 1] == g  # causal: logits[p-1] predict token p
                if tier_in:
                    in_hit += hit
                    in_n += 1
                else:
                    by_hit += hit
                    by_n += 1
    return in_hit / max(1, in_n), by_hit / max(1, by_n)


def masked_tgt(ids, ans, dev):
    """Answer-only targets: -100 everywhere except answer positions (causal
    index p-1 predicts token p). Full-sequence CE would drown the 8 answers
    per 320 tokens in filler noise (40:1)."""
    b = torch.tensor(ids, device=dev)
    tgt = torch.full_like(b[:, :-1], -100)
    for bi, gold in enumerate(ans):
        for p, g in gold.items():
            tgt[bi, p - 1] = g
    return b, tgt


def run_base(model, opt, steps, batch, seed, dev):
    rng = random.Random(seed)
    model.train()
    for _ in range(steps):
        ids, ans, _ = gen_batch(batch, rng)
        b, tgt = masked_tgt(ids, ans, dev)
        opt.zero_grad()
        loss = F.cross_entropy(model(b[:, :-1]).reshape(-1, VOCAB), tgt.reshape(-1),
                               ignore_index=-100)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
    return model


def run_mem_finetune(model, opt, steps, batch, seed, dev, lam=1.0):
    rng = random.Random(seed)
    model.train()
    for p in model.parameters():
        p.requires_grad = False
    for p in model.mem.parameters():
        p.requires_grad = True
    for _ in range(steps):
        ids, ans, facts = gen_batch(batch, rng)
        b, tgt = masked_tgt(ids, ans, dev)
        lab = torch.tensor(facts, device=dev).float() * 0.98 + 0.02  # 1 on facts, else .02
        opt.zero_grad()
        logits, gates, _, _ = model.forward_mem(b[:, :-1])
        ce = F.cross_entropy(logits.reshape(-1, VOCAB), tgt.reshape(-1), ignore_index=-100)
        aux = F.binary_cross_entropy(gates, lab[:, :-1])  # gates align with INPUT positions
        (ce + lam * aux).backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
    for p in model.parameters():
        p.requires_grad = True
    return model


def run_ctl_finetune(model, opt, steps, batch, seed, dev):
    rng = random.Random(seed)  # SAME draws as the mem arm: only the slot differs
    model.train()
    for _ in range(steps):
        ids, ans, _ = gen_batch(batch, rng)
        b, tgt = masked_tgt(ids, ans, dev)
        opt.zero_grad()
        loss = F.cross_entropy(model(b[:, :-1]).reshape(-1, VOCAB), tgt.reshape(-1),
                               ignore_index=-100)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
    return model


def gate_stats(model, batches, dev):
    gs, ls = [], []
    model.eval()
    with torch.no_grad():
        for ids, _, facts in batches[:8]:
            b = torch.tensor(ids, device=dev)
            _, gates, qs, ks = model.forward_mem(b)
            gs.append(gates.cpu())
            ls.append(torch.tensor(facts))
    g = torch.cat(gs).reshape(-1)
    l = torch.cat(ls).reshape(-1)
    pos, neg = g[l > 0.5], g[l <= 0.5]
    # AUC via rank sum (no sklearn)
    order = torch.argsort(torch.cat([pos, neg]))
    ranks = torch.empty_like(order, dtype=torch.float)
    ranks[order] = torch.arange(1, len(order) + 1, dtype=torch.float)
    n1, n0 = len(pos), len(neg)
    auc = (ranks[:n1].sum() - n1 * (n1 + 1) / 2) / max(1, n1 * n0)
    return float(g.mean()), float(pos.mean()), float(neg.mean()), float(auc)


def verdict(results):
    g = [r["mem_by"] - r["ctl_by"] for _, r in results]
    drops = [r["ctl_in"] - r["mem_in"] for _, r in results]
    gb = sum(g) / len(g)
    gain_n = sum(1 for x in g if x > 0)
    kills = []
    if gb < 0.10:
        kills.append(f"beyond gain {gb:+.3f} < +0.10")
    gm = sum(r["gmean"] for _, r in results) / len(results)
    auc = sum(r["auc"] for _, r in results) / len(results)
    if not (0.05 <= gm <= 0.95) or auc < 0.7:
        kills.append(f"gate collapse (mean g {gm:.3f}, aux-AUC {auc:.2f})")
    if sum(drops) / len(drops) > 0.03:
        kills.append("in-window drop > 3pp")
    if gain_n < 6:
        kills.append(f"gain>0 on {gain_n}/8 seeds (<6)")
    return ("KILL: " + "; ".join(kills)) if kills else "PASS", gb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--ft_steps", type=int, default=2000)
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--ft_lr", type=float, default=1e-3)
    ap.add_argument("--eval_seqs", type=int, default=128)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(args.device)
    t0 = time.time()
    print(f"s3_tiny: device={args.device} steps={args.steps}+{args.ft_steps} seeds={args.seeds}")
    erng = random.Random(4242)
    eval_batches = [gen_batch(32, erng) for _ in range(args.eval_seqs // 32)]
    results = []
    for si in range(args.seeds):
        seed = 3000 + si
        torch.manual_seed(seed)
        base = ProcLMv2(VOCAB, d=128, layers=4, attn_at=(2,), heads=4, window=WIN).to(dev)
        run_base(base, torch.optim.AdamW(base.parameters(), lr=args.lr),
                 args.steps, args.batch, seed, dev)
        sd = {k: v.cpu().clone() for k, v in base.state_dict().items()}
        # arm A: frozen backbone + fresh slot, mem-only finetune
        torch.manual_seed(seed + 1)
        ma = ProcLMv2(VOCAB, d=128, layers=4, attn_at=(2,), heads=4, window=WIN)
        ma.load_state_dict(sd, strict=False)
        ma.init_mem(v=32)
        ma.to(dev)
        run_mem_finetune(ma, torch.optim.AdamW(ma.mem.parameters(), lr=args.ft_lr),
                         args.ft_steps, args.batch, seed, dev)
        # arm B: full-model no-mem control, identical steps
        torch.manual_seed(seed + 2)
        mb = ProcLMv2(VOCAB, d=128, layers=4, attn_at=(2,), heads=4, window=WIN).to(dev)
        mb.load_state_dict(sd, strict=False)
        run_ctl_finetune(mb, torch.optim.AdamW(mb.parameters(), lr=args.ft_lr),
                         args.ft_steps, args.batch, seed, dev)
        ain, aby = evaluate(ma, eval_batches, dev, True)
        bin_, bby = evaluate(mb, eval_batches, dev, False)
        gm, gp, gn, auc = gate_stats(ma, eval_batches, dev)
        # mechanism check: same weights, gates zeroed (expect collapse like KH-1)
        with torch.no_grad():
            b0 = ma.mem.wg.bias.clone()
            ma.mem.wg.bias.fill_(-50.0)
        off_in, off_by = evaluate(ma, eval_batches, dev, True)
        with torch.no_grad():
            ma.mem.wg.bias.copy_(b0)
        row = {"mem_in": ain, "mem_by": aby, "ctl_in": bin_, "ctl_by": bby,
               "gmean": gm, "gpos": gp, "gneg": gn, "auc": auc,
               "off_by": off_by}
        results.append((seed, row))
        print(f"[seed={seed}] mem in={ain:.3f} beyond={aby:.3f} | ctl in={bin_:.3f} "
              f"beyond={bby:.3f} | g {gm:.3f} (pos {gp:.2f}/neg {gn:.3f}) auc={auc:.2f} "
              f"off={off_by:.3f} ({time.time()-t0:.0f}s)", flush=True)
    v, gb = verdict(results)
    print(f"=== verdict: {v} (beyond gain {gb:+.3f}) ===")
    os.makedirs("logs", exist_ok=True)
    json.dump({"args": vars(args), "results": results, "verdict": v,
               "elapsed_s": time.time() - t0}, open("logs/s3_tiny.json", "w"))
    print(f"wrote logs/s3_tiny.json ({time.time()-t0:.0f}s total)")


if __name__ == "__main__":
    main()
