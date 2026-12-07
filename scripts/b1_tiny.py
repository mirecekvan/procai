"""Tiny-scale B1 validation: does column-boundary forget reset buy length transfer?

Same task/eval as a1_tiny.py (symbolic add/sub direct+column). Mechanism: the
PGLR forget gate is damped at column boundaries (f *= 1-h*b, h per block,
init soft ~0.12) so each column computes from a fresh state while the carry
rides in the emitted text. b = 1 iff the previous token is a boundary
(start/SEP/W/A/EQ/+/-): causal, identical in train and generation, no table,
no L^ head (nothing to predict). Arms (paired init+data): B1 (real b) vs
control (b=0). 8 seeds.
Kills: (i) 4-6-digit column exact gain < +15pp; (ii) <=3-digit drop > 3pp;
(iii) shuffled-b keeps >50% of gain. INVALID if in-range col < 0.50.

Usage:
  CPU smoke: .venv/bin/python scripts/b1_tiny.py --steps 30 --seeds 2 --batch 8 --eval_n 20
  GPU run:   .venv/bin/python scripts/b1_tiny.py  # 12000 steps, 8 seeds, ~2h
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

PAD = 0
DIG = {str(d): 1 + d for d in range(10)}
PLUS, MINUS, EQ, W, A, SEP = 11, 12, 13, 14, 15, 16
SYM = {"+": PLUS, "-": MINUS, "=": EQ, "W": W, "A": A, ",": SEP}
VOCAB = 17
BOUNDARY = {SEP, W, A, EQ, PLUS, MINUS}


def enc(text):
    return [(DIG[c] if c.isdigit() else SYM[c]) for c in text]


def is_digit(t):
    return 1 <= t <= 10


def col_text(a, b, sub):
    ncols = max(len(str(a)), len(str(b)))
    cols, carry = [], 0
    for i in range(ncols):
        da, db = (a // 10 ** i) % 10, (b // 10 ** i) % 10
        if sub:
            d = da - db - carry
            cols.append(f"{da}-{db}-{carry}={d % 10}")
            carry = int(d < 0)
        else:
            t = da + db + carry
            cols.append(f"{da}+{db}+{carry}={t}")
            carry = int(t > 9)
    ans = a - b if sub else a + b
    return ",".join(cols) + f",A{ans}"


def gen_row(rng, lo, hi, column):
    sub = rng.random() < 0.5
    a, b = rng.randint(lo, hi), rng.randint(lo, hi)
    if sub:
        a, b = max(a, b), min(a, b)
    op = "-" if sub else "+"
    ans = str(a - b if sub else a + b)
    if column:
        return enc(f"{a}{op}{b}W"), enc(col_text(a, b, sub)), ans, sub
    return enc(f"{a}{op}{b}="), enc(ans), ans, sub


def b_flags(ids):
    """1 on tokens whose predecessor is a boundary (start-of-seq counts)."""
    out, prev = [], None
    for t in ids:
        out.append(1 if (prev is None or prev in BOUNDARY) else 0)
        prev = t
    return out


def build_row(rng, lo, hi, column):
    prompt, comp, ans, sub = gen_row(rng, lo, hi, column)
    full = prompt + comp
    return full, b_flags(full), len(prompt), ans, sub, min(max(len(ans), 1), 7)


def model_step_b1(model, tok, states, b, dev, use_b=True):
    if states is None:
        states = [None] * len(model.blocks)
    x = model.E(tok)
    new = []
    for blk, st in zip(model.blocks, states):
        x, st2 = blk.forward_step(x, st, b1=b if use_b else None)
        new.append(st2)
    return model.unembed(model.nout(x)), new


@torch.no_grad()
def generate(model, prompt, dev, n, shuffle_b=False, rng=None, use_b=True):
    """Greedy; b tracked causally (boundary = prev emitted/prompt token)."""
    states, lg = None, None
    for t, b in zip(prompt, b_flags(prompt)):
        bv = torch.tensor([b if use_b else 0], device=dev)
        lg, states = model_step_b1(model, torch.tensor([t], device=dev), states, bv, dev)
    out, bshuf = [], None
    for _ in range(n):
        t = int(torch.argmax(lg[0]))
        out.append(t)
        if t == PAD:
            break
        prev = out[-2] if len(out) > 1 else prompt[-1]
        b = 1 if prev in BOUNDARY else 0
        if shuffle_b:
            if bshuf is None:
                bshuf = [rng.random() for _ in range(n + 1)]
            b = 1 if bshuf[len(out)] < 0.3 else 0
        if not use_b:
            b = 0
        bv = torch.tensor([b], device=dev)
        lg, states = model_step_b1(model, torch.tensor([t], device=dev), states, bv, dev)
    return out


def exact_after_A(comp_ids, ans):
    txt = "".join(str(t - 1) if is_digit(t) else ("A" if t == A else "?") for t in comp_ids)
    if "A" not in txt:  # leading digit run after the FIRST A (trailing chatter ignored)
        return False
    got = ""
    for ch in txt.split("A", 1)[1]:
        if not ch.isdigit():
            break
        got += ch
    return got == ans and got != ""


def exact_direct(comp_ids, ans, maxlen=8):
    got = ""
    for t in comp_ids[:maxlen]:  # leading run: a right answer plus chatter still counts
        if not is_digit(t):
            break
        got += str(t - 1)
    return got == ans


ITOA = {v: k for k, v in list(DIG.items()) + [("+", PLUS), ("-", MINUS), ("=", EQ),
                                              ("W", W), ("A", A), (",", SEP)]}


def decode(ids):
    return "".join(ITOA.get(t, "?") for t in ids)


def partial_after_A(comp_ids, ans, gold_ids):
    def txt(ids):
        return "".join(str(t - 1) if is_digit(t) else ("A" if t == A else "?") for t in ids)
    got = txt(comp_ids).split("A")[-1] if "A" in txt(comp_ids) else ""
    gotd = "".join(c for c in got if c.isdigit())
    n = max(len(ans), 1)
    df = sum(1 for a, b in zip(gotd.rjust(len(ans), "?"), ans) if a == b) / n
    gcol = txt(gold_ids).split("A")[0].split(",")
    ecol = txt(comp_ids).split("A")[0].split(",")
    cf = sum(1 for a, b in zip(ecol, gcol) if a == b) / max(1, len(gcol))
    return df, cf


def teacher_forced_digits(model, prompt, comp, use_b, dev):
    full = prompt + comp
    ids = torch.tensor([full], device=dev)
    if use_b:
        b = torch.tensor([b_flags(full)], device=dev)
        logits, _ = model.forward_b1(ids, b)
    else:
        logits = model(ids)
    pred = logits[0].argmax(-1).tolist()
    ok = tot = 0
    for j, t in enumerate(comp):
        if is_digit(t):
            tot += 1
            ok += pred[len(prompt) + j - 1] == t if len(prompt) + j - 1 >= 0 else False
    return ok / max(1, tot)


@torch.no_grad()
def evaluate(model, n, lo, hi, dev, tag="", use_b=False, seed=0, dump=0):
    rng = random.Random(999 if tag == "ood" else 777)
    srng = random.Random(seed)
    res = {"col": [], "dir": [], "colsh": [], "part": [], "tf": []}
    shown = 0
    for _ in range(n):
        for column in (True, False):
            prompt, comp, ans, sub = gen_row(rng, lo, hi, column)
            if column:
                out = generate(model, prompt, dev, 80, use_b=use_b)
                res["col"].append((exact_after_A(out, ans), sub))
                res["part"].append(partial_after_A(out, ans, comp) + (sub,))
                if shown < dump:
                    print(f"    gen[{tag}]: P={decode(prompt)} | G={decode(out)[:90]} | want={decode(comp)[:90]}")
                    shown += 1
                sout = generate(model, prompt, dev, 80, shuffle_b=True, rng=srng, use_b=use_b)
                res["colsh"].append((exact_after_A(sout, ans), sub))
                res["tf"].append((teacher_forced_digits(model, prompt, comp, use_b, dev), sub))
            else:
                out = generate(model, prompt, dev, 10, use_b=use_b)
                res["dir"].append((exact_direct(out, ans), sub))
    return res


def verdict(results):
    mean = lambda xs: sum(h for h, _ in xs) / max(1, len(xs))
    bv = [r for s, r in results["b1"]]
    ct = [r for s, r in results["ctl"]]
    g_col = sum(r["col_ood"] for r in bv) / len(bv) - sum(r["col_ood"] for r in ct) / len(ct)
    g_sh = sum(r["colsh_ood"] for r in bv) / len(bv) - sum(r["col_ood"] for r in ct) / len(ct)
    drop = sum(r["col_in"] for r in ct) / len(ct) - sum(r["col_in"] for r in bv) / len(bv)
    learn = (sum(r["col_in"] for r in bv) + sum(r["col_in"] for r in ct)) / (2 * len(bv))
    if learn < 0.50:
        return (f"INVALID: in-range col {learn:.2f} < 0.50 (rerun longer/bigger, "
                f"do not read as KILL)"), 0.0
    keep = (g_sh / g_col) if g_col > 1e-9 else 1.0
    kills = []
    if g_col < 0.15:
        kills.append(f"4-6 col gain {g_col:+.3f} < +0.15")
    if drop > 0.03:
        kills.append(f"in-range drop {drop:+.3f} > 3pp")
    if keep > 0.50:
        kills.append(f"shuffled keeps {keep:.0%} of gain (>50%)")
    return ("KILL: " + "; ".join(kills)) if kills else "PASS", g_col


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--eval_n", type=int, default=100)
    ap.add_argument("--seed0", type=int, default=6000)
    ap.add_argument("--dump", type=int, default=0, help="print N sample generations per eval")
    ap.add_argument("--out", default="logs/b1_tiny.json")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(args.device)
    t0 = time.time()
    print(f"b1_tiny: device={args.device} steps={args.steps} seeds={args.seeds} batch={args.batch}")
    results = {"b1": [], "ctl": []}
    for si in range(args.seeds):
        seed = args.seed0 + si
        for arm, use_b in (("b1", True), ("ctl", False)):
            torch.manual_seed(seed)
            model = ProcLMv2(VOCAB, d=128, layers=4, attn_at=(2,), heads=4,
                             window=64).to(dev)
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
            rng = random.Random(seed)
            model.train()
            for step in range(args.steps):
                rows = [build_row(rng, 0, 999, rng.random() < 0.5) for _ in range(args.batch)]
                mx = max(len(r[0]) for r in rows)
                b = torch.tensor([r[0] + [PAD] * (mx - len(r[0])) for r in rows], device=dev)
                tgt = b[:, 1:].masked_fill(b[:, 1:] == PAD, -100)
                for i, r in enumerate(rows):
                    if r[2] > 1:
                        tgt[i, :r[2] - 1] = -100
                opt.zero_grad()
                if use_b:
                    bb = torch.tensor([r[1] + [0] * (mx - len(r[1])) for r in rows], device=dev)
                else:  # control: same code path, b forced 0 (bit-exact base + lenhead)
                    bb = torch.zeros_like(b)
                logits, llen = model.forward_b1(b[:, :-1], bb[:, :-1])
                loss = F.cross_entropy(logits.reshape(-1, VOCAB), tgt.reshape(-1),
                                       ignore_index=-100)
                L = torch.tensor([r[5] for r in rows], device=dev)
                loss = loss + F.cross_entropy(llen, L)
                loss.backward()
                opt.step()
            ev_in = evaluate(model, args.eval_n, 0, 999, dev, tag="in", use_b=use_b, seed=seed,
                               dump=args.dump)
            ev_ood = evaluate(model, args.eval_n, 1000, 999999, dev, tag="ood", use_b=use_b,
                              seed=seed, dump=args.dump)
            mean = lambda xs: sum(h for h, _ in xs) / max(1, len(xs))
            submean = lambda xs: sum(h for h, s in xs if s) / max(1, sum(1 for _, s in xs if s))
            row = {"col_in": mean(ev_in["col"]), "dir_in": mean(ev_in["dir"]),
                   "col_ood": mean(ev_ood["col"]), "dir_ood": mean(ev_ood["dir"]),
                   "colsh_ood": mean(ev_ood["colsh"]),
                   "sub_col_ood": submean(ev_ood["col"]),
                   "part_d_ood": sum(d for d, _, _ in ev_ood["part"]) / max(1, len(ev_ood["part"])),
                   "part_c_ood": sum(c for _, c, _ in ev_ood["part"]) / max(1, len(ev_ood["part"])),
                   "part_d_in": sum(d for d, _, _ in ev_in["part"]) / max(1, len(ev_in["part"])),
                   "part_c_in": sum(c for _, c, _ in ev_in["part"]) / max(1, len(ev_in["part"])),
                   "tf_in": sum(h for h, _ in ev_in["tf"]) / max(1, len(ev_in["tf"])),
                   "tf_ood": sum(h for h, _ in ev_ood["tf"]) / max(1, len(ev_ood["tf"]))}
            if use_b:
                hh = [float(torch.sigmoid(b.b1_hard).item()) for b in model.blocks
                      if hasattr(b, "b1_hard")]
                row["hard"] = sum(hh) / max(1, len(hh))
            else:
                row["hard"] = 0.0
            results[arm].append((seed, row))
            print(f"[{arm} seed={seed}] in_col={row['col_in']:.3f} ood_col={row['col_ood']:.3f} "
                  f"(sub {row['sub_col_ood']:.3f}) TF={row['tf_ood']:.2f}/{row['tf_in']:.2f} "
                  f"shuf={row['colsh_ood']:.3f} partC={row['part_c_ood']:.2f}/{row['part_c_in']:.2f} "
                  f"hard={row['hard']:.2f} ({time.time()-t0:.0f}s)", flush=True)
    v, g = verdict(results)
    print(f"=== verdict: {v} (gain={g:+.3f}) ===")
    os.makedirs("logs", exist_ok=True)
    json.dump({"args": vars(args), "results": results, "verdict": v,
               "elapsed_s": time.time() - t0}, open(args.out, "w"))
    print(f"wrote {args.out} ({time.time()-t0:.0f}s total)")


if __name__ == "__main__":
    main()
