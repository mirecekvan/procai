"""Tiny-scale S1 validation: does Place-Value Gating buy length transfer?

Task: symbolic add/sub. Direct rows `27+35=` -> `62`; column rows `27+35W` ->
`7+5+0=12,2+3+1=6,A62` (ones-first columns like gen_trace, `A` heads answer).
Train operands <=999 (add+sub, 50/50 direct/column); test fresh <=999 (guard)
+ 4-6-digit OOD. s providers: prompt digits R2L-in-run (exact); emitted column
digits = SEP-count (column index: totals sit before the next SEP, so eq-count
would mislabel them +1); emitted direct digits = L^ (length head) or
oracle-gold (upper bound) or shuffled (ablation).

Arms (paired init, same seed): PVG (real s) vs control (s=EMPTY everywhere,
same code path, zero bias). 8 seeds. Pre-registered kills (§ARCH_V4 S1):
(i) 4-6-digit column exact gain < +15pp over control; (ii) <=3-digit drop >
3pp; (iii) shuffled-s keeps >50% of the gain (must COME from significance);
(iv) L^ <90% on 4-6-digit (direct heads inconclusive, column verdict stands).
Subtraction leads (non-commutative operand-ordering discriminator); loop-depth
arm is a separate session (needs R1 machinery), NOT this file.

Usage:
  CPU smoke: .venv/bin/python scripts/pv_tiny.py --steps 30 --seeds 2 --batch 8 --eval_n 20
  GPU run:   .venv/bin/python scripts/pv_tiny.py  # 4000 steps, 8 seeds, ~2-4h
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

# --- tiny symbolic vocab ---
PAD = 0
DIG = {str(d): 1 + d for d in range(10)}
PLUS, MINUS, EQ, W, A, SEP = 11, 12, 13, 14, 15, 16
SYM = {"+": PLUS, "-": MINUS, "=": EQ, "W": W, "A": A, ",": SEP}
VOCAB = 17
EMPTY_S = 16


def enc(text):
    return [(DIG[c] if c.isdigit() else SYM[c]) for c in text]


def is_digit(t):
    return 1 <= t <= 10


def col_text(a, b, sub):
    """Ones-first columns + A-answer, our gen_trace dialect, symbolic."""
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


def s_prompt(ids):
    """Exact R2L-in-run significance for fully-observed prompt digits."""
    s = [EMPTY_S] * len(ids)
    i = 0
    while i < len(ids):
        if is_digit(ids[i]):
            j = i
            while j + 1 < len(ids) and is_digit(ids[j + 1]):
                j += 1
            for k in range(i, j + 1):
                s[k] = min(j - k, 15)
            i = j + 1
        else:
            i += 1
    return s


def s_completion_gold(comp, answer, column):
    """Train-time s for completions: column -> SEP-count (column index); direct
    -> R2L of gold. SEP-count, NOT eq-count: totals sit BEFORE the next SEP,
    so eq-count mislabels them +1 (colliding with the next column)."""
    if not column:
        out, k = [], len(answer) - 1
        for t in comp:
            out.append(min(k, 15) if is_digit(t) else EMPTY_S)
            if is_digit(t):
                k -= 1
        return out
    out, col = [], 0
    for t in comp:
        out.append(col if is_digit(t) else EMPTY_S)
        if t == SEP:
            col += 1
    return out


def build_row(rng, lo, hi, column):
    prompt, comp, ans, sub = gen_row(rng, lo, hi, column)
    s = s_prompt(prompt) + s_completion_gold(comp, ans, column)
    L = min(max(len(ans), 1), 7)
    return prompt + comp, s, len(prompt), ans, sub, L


@torch.no_grad()
def generate(model, prompt, s_fn, dev, n):
    """Greedy with causal s: prompt stepped with exact R2L s (same math as
    prefill, token by token so PVG applies), then s_fn(emitted) per step.
    Out-of-range s is forced EMPTY (never wraps into a wrong embedding)."""
    states, lg = None, None
    for t, s in zip(prompt, s_prompt(prompt)):
        pvg = (torch.tensor([s], device=dev), model.pv_table)
        lg, states = model_step_pvg(model, torch.tensor([t], device=dev), states, pvg, dev)
    out = []
    for _ in range(n):
        t = int(torch.argmax(lg[0]))
        out.append(t)
        if t == PAD:
            break
        s = s_fn(out)
        s = s if isinstance(s, int) and 0 <= s <= 15 else EMPTY_S
        pvg = (torch.tensor([s], device=dev), model.pv_table)
        lg, states = model_step_pvg(model, torch.tensor([t], device=dev), states, pvg, dev)
    return out


def model_step_pvg(model, tok, states, pvg, dev):
    if states is None:
        states = [None] * len(model.blocks)
    x = model.E(tok)
    new = []
    for b, st in zip(model.blocks, states):
        if hasattr(b, "pglr") and b.pglr:
            x, st2 = b.forward_step(x, st, pvg=pvg)
        else:
            x, st2 = b.forward_step(x, st)
        new.append(st2)
    return model.unembed(model.nout(x)), new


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


def partial_after_A(comp_ids, ans, gold_ids):
    """Diagnostic (not gated): fraction of answer digits right + fraction of
    emitted columns exactly matching gold columns. Exact-match needs CE<<0.1
    (0.8^35 traces); partials show separation while exact is still at floor."""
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


def exact_direct(comp_ids, ans, maxlen=8):
    got = ""
    for t in comp_ids[:maxlen]:  # leading run: a right answer plus chatter still counts
        if not is_digit(t):
            break
        got += str(t - 1)
    return got == ans


def teacher_forced_digits(model, prompt, comp, use_s, dev):
    """Computation WITHOUT emission: teacher-force the gold prefix, score each
    completion digit. Separates 'can it compute columns' from 'can it emit
    long traces'. PVG arm uses train-style s (gold); control uses EMPTY."""
    full = prompt + comp
    ids = torch.tensor([full], device=dev)
    if use_s:
        s = s_prompt(prompt) + s_completion_gold(comp, None, True)
        logits, _ = model.forward_pvg(ids, torch.tensor([s], device=dev))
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
def evaluate(model, n, lo, hi, dev, tag="", use_s=False):
    """(col, direct-L, direct-oracle, Lacc, col-shuffled) exact-match + sub splits."""
    """(col, direct-L, direct-oracle, Lacc, col-shuffled) exact-match + sub splits."""
    rng = random.Random(999 if tag == "ood" else 777)
    res = {"col": [], "dirL": [], "dirO": [], "L": [], "colsh": [], "part": [], "colE": [], "partE": [], "tf": []}
    for _ in range(n):
        for column in (True, False):
            prompt, comp, ans, sub = gen_row(rng, lo, hi, column)
            if column:
                out = generate(model, prompt, lambda ot: sum(1 for t in ot if t == SEP), dev, 80)
                res["col"].append((exact_after_A(out, ans), sub))
                res["part"].append(partial_after_A(out, ans, comp) + (sub,))
                sout = generate(model, prompt,
                                lambda ot: (sum(1 for t in ot if t == SEP) + 3) % 8, dev, 80)
                res["colsh"].append((exact_after_A(sout, ans), sub))
                eout = generate(model, prompt, lambda ot: EMPTY_S, dev, 80)
                res["colE"].append((exact_after_A(eout, ans), sub))
                res["partE"].append(partial_after_A(eout, ans, comp) + (sub,))
                res["tf"].append((teacher_forced_digits(model, prompt, comp, use_s, dev), sub))
            else:
                ids = torch.tensor([prompt], device=dev)
                sp = torch.tensor([s_prompt(prompt)], device=dev)
                _, lenlg = model.forward_pvg(ids, sp)
                Lpred = int(torch.argmax(lenlg[0]))
                res["L"].append((Lpred == min(max(len(ans), 1), 7), sub))
                outL = generate(model, prompt,
                                lambda ot, L=Lpred: L - 1 - sum(1 for t in ot if is_digit(t)),
                                dev, 10)
                res["dirL"].append((exact_direct(outL, ans), sub))
                Lo = len(ans)
                outO = generate(model, prompt,
                                lambda ot: Lo - 1 - sum(1 for t in ot if is_digit(t)), dev, 10)
                res["dirO"].append((exact_direct(outO, ans), sub))
    return res


def verdict(results):
    mean = lambda xs: sum(xs) / max(1, len(xs))
    pv = [r for s, r in results["pvg"]]
    ct = [r for s, r in results["ctl"]]
    g_col = mean([r["col_ood"] for r in pv]) - mean([r["col_ood"] for r in ct])
    g_sh = mean([r["colsh_ood"] for r in pv]) - mean([r["col_ood"] for r in ct])
    drop = mean([r["col_in"] for r in ct]) - mean([r["col_in"] for r in pv])
    Lacc = mean([r["L_ood"] for r in pv])
    learn = (mean([r["col_in"] for r in pv]) + mean([r["col_in"] for r in ct])) / 2
    if learn < 0.50:  # precondition failed: task itself not learned, verdict void
        return (f"INVALID: in-range col {learn:.2f} < 0.50 (rerun longer/bigger, "
                f"do not read as KILL)"), g_col, drop, 0.0, Lacc
    keep = (g_sh / g_col) if g_col > 1e-9 else 1.0
    kills = []
    if g_col < 0.15:
        kills.append(f"4-6 col gain {g_col:+.3f} < +0.15")
    if drop > 0.03:
        kills.append(f"in-range drop {drop:+.3f} > 3pp")
    if keep > 0.50:
        kills.append(f"shuffled keeps {keep:.0%} of gain (>50%)")
    if Lacc < 0.90:
        kills.append(f"L^ acc {Lacc:.2f} < 0.90 (direct heads inconclusive)")
    return ("KILL: " + "; ".join(kills)) if kills else "PASS", g_col, drop, keep, Lacc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--pvg_lrmult", type=float, default=1.0,
                    help="LR multiplier for pv_table/pvg_U (diagnose zero-init thrash)")
    ap.add_argument("--eval_n", type=int, default=100)
    ap.add_argument("--out", default="logs/pv_tiny.json")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(args.device)
    t0 = time.time()
    print(f"pv_tiny: device={args.device} steps={args.steps} seeds={args.seeds} batch={args.batch}")
    results = {"pvg": [], "ctl": []}
    for si in range(args.seeds):
        seed = 2000 + si
        for arm, use_s in (("pvg", True), ("ctl", False)):
            torch.manual_seed(seed)  # paired init: identical weights, s differs
            model = ProcLMv2(VOCAB, d=128, layers=4, attn_at=(2,), heads=4,
                             window=64).to(dev)
            if not use_s:  # control: same code path, s forced EMPTY in data below
                pass
            if args.pvg_lrmult != 1.0:
                pv = [p for n, p in model.named_parameters() if "pv_" in n or ".pvg_" in n]
                rest = [p for n, p in model.named_parameters()
                        if not ("pv_" in n or ".pvg_" in n)]
                opt = torch.optim.AdamW([{"params": rest, "lr": args.lr},
                                         {"params": pv, "lr": args.lr * args.pvg_lrmult}])
            else:
                opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
            rng = random.Random(seed)
            model.train()
            for step in range(args.steps):
                rows = []
                for _ in range(args.batch):
                    ids, s, plen, ans, sub, L = build_row(rng, 0, 999, rng.random() < 0.5)
                    if not use_s:
                        s = [EMPTY_S] * len(ids)
                    rows.append((ids, s, plen, ans, sub, L))
                mx = max(len(r[0]) for r in rows)
                b = torch.tensor([r[0] + [PAD] * (mx - len(r[0])) for r in rows], device=dev)
                s = torch.tensor([r[1] + [EMPTY_S] * (mx - len(r[1])) for r in rows], device=dev)
                tgt = b[:, 1:].masked_fill(b[:, 1:] == PAD, -100)
                for i, r in enumerate(rows):
                    if r[2] > 1:
                        tgt[i, :r[2] - 1] = -100
                opt.zero_grad()
                lp = torch.tensor([r[2] - 1 for r in rows], device=dev)  # prompt-end read
                logits, llen = model.forward_pvg(b[:, :-1], s[:, :-1], lp)
                ce = F.cross_entropy(logits.reshape(-1, VOCAB), tgt.reshape(-1), ignore_index=-100)
                L = torch.tensor([r[5] for r in rows], device=dev)
                (ce + F.cross_entropy(llen, L)).backward()
                opt.step()
            ev_in = evaluate(model, args.eval_n, 0, 999, dev, tag="in", use_s=use_s)
            ev_ood = evaluate(model, args.eval_n, 1000, 999999, dev, tag="ood", use_s=use_s)
            mean = lambda xs: sum(h for h, _ in xs) / max(1, len(xs))
            submean = lambda xs: sum(h for h, s in xs if s) / max(1, sum(1 for _, s in xs if s))
            row = {"col_in": mean(ev_in["col"]), "dir_in": mean(ev_in["dirL"]),
                   "col_ood": mean(ev_ood["col"]), "dirL_ood": mean(ev_ood["dirL"]),
                   "dirO_ood": mean(ev_ood["dirO"]), "L_ood": mean(ev_ood["L"]),
                   "colsh_ood": mean(ev_ood["colsh"]),
                   "sub_col_ood": submean(ev_ood["col"]),
                   "part_d_ood": sum(d for d, _, _ in ev_ood["part"]) / max(1, len(ev_ood["part"])),
                   "part_c_ood": sum(c for _, c, _ in ev_ood["part"]) / max(1, len(ev_ood["part"])),
                   "part_d_in": sum(d for d, _, _ in ev_in["part"]) / max(1, len(ev_in["part"])),
                   "part_c_in": sum(c for _, c, _ in ev_in["part"]) / max(1, len(ev_in["part"])),
                   "colE_ood": mean(ev_ood["colE"]), "colE_in": mean(ev_in["colE"]),
                   "tf_in": sum(h for h, _ in ev_in["tf"]) / max(1, len(ev_in["tf"])),
                   "tf_ood": sum(h for h, _ in ev_ood["tf"]) / max(1, len(ev_ood["tf"])),
                   "partE_d_in": sum(d for d, _, _ in ev_in["partE"]) / max(1, len(ev_in["partE"])),
                   "partE_c_in": sum(c for _, c, _ in ev_in["partE"]) / max(1, len(ev_in["partE"]))}
            results[arm].append((seed, row))
            print(f"[{arm} seed={seed}] in_col={row['col_in']:.3f} ood_col={row['col_ood']:.3f} "
                  f"(sub {row['sub_col_ood']:.3f}) ood_dirL={row['dirL_ood']:.3f} "
                  f"ood_dirO={row['dirO_ood']:.3f} L={row['L_ood']:.2f} "
                  f"shuf={row['colsh_ood']:.3f} partD={row['part_d_ood']:.2f}/{row['part_d_in']:.2f} "
                  f"partC={row['part_c_ood']:.2f}/{row['part_c_in']:.2f} "
                  f"EmptyGen={row['colE_in']:.3f}/{row['partE_c_in']:.2f} "
                  f"TF={row['tf_ood']:.2f}/{row['tf_in']:.2f} ({time.time()-t0:.0f}s)", flush=True)
    v, g, d, k, l = verdict(results)
    print(f"=== verdict: {v} (gain={g:+.3f} drop={d:+.3f} shuffled-keep={k:.0%} L={l:.2f}) ===")
    os.makedirs("logs", exist_ok=True)
    json.dump({"args": vars(args), "results": results, "verdict": v,
               "elapsed_s": time.time() - t0}, open(args.out, "w"))
    print(f"wrote {args.out} ({time.time()-t0:.0f}s total)")


if __name__ == "__main__":
    main()
