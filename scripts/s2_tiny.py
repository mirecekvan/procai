"""Tiny-scale S2 validation: does a residue-checksum audit catch wrong digits?

Task: symbolic add/mul, DIRECT rows only (`27+35=` -> `62`+EOS, `27*35=` ->
`945`+EOS). Operands 2-4 digits, cells (op x len_a x len_b) = 18, uniform.
d=128 L=4 attn@2, from scratch. Eval rows come from a deterministic 1/8 key
split that training never sees, stratified over the 18 cells and IDENTICAL for
every arm and seed (paired eval, low variance).

Heads (procai.audit.ResidueHeads, linear): m^ = digit-sum(answer) mod 9 (9-way),
n^ = answer mod 11 (11-way). Both are read at the LAST PROMPT POSITION (the
position that predicts the first answer digit), so the head input holds the
problem and NOT the emitted digits -- independence by construction timing
(ARCH_V4 S2 amendment). Placement EARLY (m^ on blocks[1] output, n^ on
blocks[2] output = the L=4 analogue of block 8/10 in the 16-block v4 config) is
PRIMARY; FINAL (both heads on the normalised top hidden) is the ablation.
The residue is a function of the OPERANDS' residues (digit-sum(a*b) mod 9 ==
(a mod 9)(b mod 9) mod 9), so the head can be right where the digits are wrong.

Arms (paired init, same seed, same data stream): AUDIT = trunk + BOTH head
placements trained jointly, CE + 0.1*(mCE+nCE) per placement; CTL = trunk with
CE only (greedy-only control, no heads at all).

Pre-registered kills (docs/ARCH_V4.md S2), computed on AUDIT / EARLY placement:
 (i)   mod-9 head accuracy < 85% on held-out rows;
 (ii)  filtered best-of-8 accuracy < greedy accuracy + 5pp (same trunk);
 (iii) false-reject > 15% (correct candidates rejected by the host check);
 (iv)  correlated errors: P(head wrong | digits wrong) / P(head wrong) > 2.
       "head wrong" = m^ or n^ disagrees with the GOLD residues, "digits wrong"
       = the greedy decode is not exact. Also reported: the deployable
       consequence P(check passes | candidate wrong) and per-op splits, because
       the pooled ratio mixes cells of very different difficulty.
Verdict is INVALID (not KILL) when the trunk is too weak to audit
(greedy < 5%) -- rerun longer. Kill (iv) is INCONCLUSIVE when fewer than 20
held-out rows have wrong digits. Nothing here is tuned post-hoc: k=8, temp=0.8,
lambda=0.1, and the four thresholds are fixed before the run.

MEASURED CAVEAT (this harness, d=128/L=4, 2026-12-07; do not skip it): at the
pre-registered lambda=0.1 the residue head stays at CHANCE for >=3-digit
operands even when the trunk solves the arithmetic (3 seeds, 2-3 digit add:
m9 = 0.118/0.160/0.132 at token-acc 0.98-0.99). The residue feature is not free
-- the trunk has to build an aggregate-then-mod-9 feature at the read position,
and 0.1 x CE is too weak to build it. Same setup at lambda=1.0: m9 =
0.850/0.643/0.807 (3000 steps), 0.976 (6000 steps); 2-digit operands reach 1.000
already at lambda=0.1; 4-digit operands stay at chance even at lambda=1.0.
So with the DEFAULT cell mix (2-4 digits, lambda=0.1) kill (i) fires for an
OPTIMIZATION reason, not because the audit idea fails. Before trusting a KILL,
re-run with `--max_len 2` (head provably learnable) or raise `--lam`, and only
then read kill (i) as a statement about S2.

Usage:
  CPU smoke: .venv/bin/python scripts/s2_tiny.py --steps 30 --seeds 2 --batch 8 --eval_n 36
  GPU run:   .venv/bin/python scripts/s2_tiny.py  # 4000 steps, 8 seeds, ~2-4h
  feasible:  .venv/bin/python scripts/s2_tiny.py --max_len 2   # head reaches ~1.0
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

from procai.audit import (ResidueHeads, digit_sum_ok, read_at, residue_targets,
                          select_survivor, selftest, trunk_forward)
from procai.sample import sample_next_batch
from procai.torch_model import ProcLMv2

# --- tiny symbolic vocab (digits are single tokens: no tokenizer confound) ---
PAD, EOS = 0, 14
DIG = {str(d): 1 + d for d in range(10)}
PLUS, TIMES, EQ = 11, 12, 13
SYM = {"+": PLUS, "*": TIMES, "=": EQ}
VOCAB = 15


def cells_for(max_len):
    return [(op, la, lb) for op in ("+", "*")
            for la in range(2, max_len + 1) for lb in range(2, max_len + 1)]


CELLS = cells_for(4)  # the pre-registered 2-4 digit mix; --max_len narrows it


def enc(text):
    return [(DIG[c] if c.isdigit() else SYM[c]) for c in text]


def is_digit(t):
    return 1 <= t <= 10


def heldout(op, a, b):
    """Deterministic 1/8 held-out split (int key, no str hashing); add and mul
    use different residues so an eval row never leaks across operators."""
    key = a * 100000 + b  # unique per (a, b), b < 100000
    return key % 8 == (0 if op == "+" else 1)


def gen_cell(rng, op, la, lb, want_heldout):
    for _ in range(100000):
        a = rng.randint(10 ** (la - 1), 10 ** la - 1)
        b = rng.randint(10 ** (lb - 1), 10 ** lb - 1)
        if heldout(op, a, b) != want_heldout:
            continue
        ans = a + b if op == "+" else a * b
        return enc(f"{a}{op}{b}="), enc(str(ans)) + [EOS], str(ans), op, (la, lb)
    raise RuntimeError(f"cell {op}{la}x{lb} exhausted")


def gen_row(rng, want_heldout, cells=None):
    """One random training row: uniform over the cell mix."""
    cells = cells or CELLS
    op, la, lb = cells[rng.randrange(len(cells))]
    return gen_cell(rng, op, la, lb, want_heldout)


def build_eval(n, seed=4242, cells=None):
    """Held-out rows, stratified over the cells, identical for every arm/seed."""
    rng = random.Random(seed)
    cells = cells or CELLS
    per = max(1, n // len(cells))
    items = []
    for op, la, lb in cells:
        for _ in range(per):
            items.append(gen_cell(rng, op, la, lb, True))
    return items


def make_batch(rows, dev):
    seqs = [r[0] + r[1] for r in rows]
    mx = max(len(s) for s in seqs)
    b = torch.tensor([s + [PAD] * (mx - len(s)) for s in seqs], device=dev)
    inp = b[:, :-1]
    tgt = b[:, 1:].masked_fill(b[:, 1:] == PAD, -100)
    for i, r in enumerate(rows):  # loss on the answer only (prompt is given)
        tgt[i, :len(r[0]) - 1] = -100
    pos = torch.tensor([len(r[0]) - 1 for r in rows], device=dev)  # head read pos
    m = torch.tensor([residue_targets(r[2])[0] for r in rows], device=dev)
    n = torch.tensor([residue_targets(r[2])[1] for r in rows], device=dev)
    return inp, tgt, pos, m, n


def train_arm(arm, seed, args, dev):
    """One arm, one seed. AUDIT and CTL share init AND the data stream."""
    torch.manual_seed(seed)  # paired init: identical trunk weights in both arms
    model = ProcLMv2(VOCAB, d=args.d, layers=args.layers, attn_at=(2,),
                     heads=4, window=64).to(dev)
    heads_e = heads_f = None
    params = list(model.parameters())
    if arm == "audit":  # created AFTER the trunk so the trunk init stays paired
        heads_e = ResidueHeads(args.d).to(dev)
        heads_f = ResidueHeads(args.d).to(dev)
        params += list(heads_e.parameters()) + list(heads_f.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr)
    rng = random.Random(seed)  # same draws in both arms
    cells = cells_for(args.max_len)
    model.train()
    for step in range(args.steps):
        rows = [gen_row(rng, False, cells) for _ in range(args.batch)]
        inp, tgt, pos, m, n = make_batch(rows, dev)
        opt.zero_grad()
        logits, final, hmap = trunk_forward(model, inp, read_blocks=(args.em, args.en))
        loss = F.cross_entropy(logits.reshape(-1, VOCAB), tgt.reshape(-1),
                               ignore_index=-100)
        aux = None
        if arm == "audit":
            cm_e, cn_e = heads_e.loss(read_at(hmap[args.em], pos),
                                      read_at(hmap[args.en], pos), m, n)
            cm_f, cn_f = heads_f.loss(read_at(final, pos), None, m, n)
            aux = (cm_e + cn_e + cm_f + cn_f)
            loss = loss + args.lam * aux
        loss.backward()
        opt.step()
        if (step + 1) % max(1, args.steps // 4) == 0:
            extra = "" if aux is None else f" aux={aux.item():.4f}"
            print(f"    [{arm} seed={seed}] step {step+1}/{args.steps} "
                  f"loss={loss.item():.4f}{extra}", flush=True)
    return model, heads_e, heads_f


@torch.no_grad()
def gen_candidates(model, prompt, dev, k, max_new, temp, greedy=False, seed=None):
    """k batched continuations of ONE prompt (identical rows => no padding mask;
    the stateful path carries none). Returns (ids[k][L], logprobs[k][L])."""
    if seed is not None:
        torch.manual_seed(seed)
    ids = torch.tensor([prompt] * k, device=dev)
    lg, st = model.prefill(ids)
    out, lps, alive = [[] for _ in range(k)], [[] for _ in range(k)], [True] * k
    for _ in range(max_new):
        lp = F.log_softmax(lg.float(), -1)
        t = lg.argmax(-1) if greedy else sample_next_batch(lg, temp=temp, top_k=0)
        tok = t.tolist()
        lpv = lp.gather(1, t.view(-1, 1)).squeeze(1).tolist()
        for r in range(k):
            if alive[r]:
                out[r].append(tok[r])
                lps[r].append(lpv[r])
                if tok[r] == EOS:
                    alive[r] = False
        if not any(alive):
            break
        lg, st = model.forward_step(t, st)
    return out, lps


def cand_answer(ids, lps):
    """Leading digit run -> (answer string, total logprob of that run)."""
    ds, tot = [], 0.0
    for t, lp in zip(ids, lps):
        if not is_digit(t):
            break
        ds.append(str(t - 1))
        tot += lp
    return "".join(ds), tot


def corrupt(ans, rng):
    """1-digit slip and adjacent transposition of a gold answer (ARCH test)."""
    i = rng.randrange(len(ans))
    d = rng.choice([c for c in range(10) if c != int(ans[i])])
    slip = ans[:i] + str(d) + ans[i + 1:]
    if len(ans) < 2:
        return slip, None
    j = rng.randrange(len(ans) - 1)
    t = list(ans)
    t[j], t[j + 1] = t[j + 1], t[j]
    transp = "".join(t)
    return slip, (transp if transp != ans else None)


@torch.no_grad()
def evaluate(model, heads_e, heads_f, items, args, dev, seed):
    """Greedy / best-of-8+rejection / oracle, head accuracy, independence."""
    model.eval()
    crng = random.Random(777)
    c = {k: 0 for k in ("n", "greedy", "oracle", "n_dw", "n_corr_cand",
                        "n_cand", "n_surv_items", "fallback")}
    by_op = {op: {"n": 0, "greedy": 0, "oracle": 0, "filt": 0, "dw": 0, "hw": 0,
                  "hw_dw": 0} for op in ("+", "*")}
    head = {p: {"m9": 0, "n11": 0, "hw": 0, "hw_dw": 0, "miss": 0, "fr": 0,
                "slip": 0, "slip_n": 0, "transp": 0, "transp_n": 0}
            for p in ("early", "final")}
    filt = {p: {"ok": 0, "ok_mean": 0} for p in ("early", "final")}
    for qi, (prompt, _comp, ans, op, _lens) in enumerate(items):
        gm, gn = residue_targets(ans)
        pos = torch.tensor([len(prompt) - 1], device=dev)
        if heads_e is not None:
            _, final, hmap = trunk_forward(model, torch.tensor([prompt], device=dev),
                                           read_blocks=(args.em, args.en))
            me, ne = heads_e.predict(read_at(hmap[args.em], pos),
                                     read_at(hmap[args.en], pos))
            mf, nf = heads_f.predict(read_at(final, pos))
            preds = {"early": (int(me), int(ne)), "final": (int(mf), int(nf))}
        else:
            preds = {}
        g_ids, g_lps = gen_candidates(model, prompt, dev, 1, args.max_new, 0.0,
                                      greedy=True)
        g_ans, _ = cand_answer(g_ids[0], g_lps[0])
        c_ids, c_lps = gen_candidates(model, prompt, dev, args.k, args.max_new,
                                      args.temp, seed=seed * 100003 + qi)
        cands = [cand_answer(i, lp) for i, lp in zip(c_ids, c_lps)]
        corr = [r for r in range(args.k) if cands[r][0] == ans]
        g_ok = g_ans == ans
        c["n"] += 1
        c["greedy"] += g_ok
        c["oracle"] += bool(corr)
        c["n_dw"] += not g_ok
        c["n_corr_cand"] += len(corr)
        c["n_cand"] += args.k
        o = by_op[op]
        o["n"] += 1
        o["greedy"] += g_ok
        o["oracle"] += bool(corr)
        o["dw"] += not g_ok
        slip, transp = corrupt(ans, crng)
        for p, (pm, pn) in preds.items():
            hp = head[p]
            hw = (pm != gm) or (pn != gn)
            hp["m9"] += pm == gm
            hp["n11"] += pn == gn
            hp["hw"] += hw
            hp["hw_dw"] += hw and not g_ok
            # best-of-8 with rejection; survivors ranked by likelihood, no
            # survivors -> greedy fallback (select_survivor returns -1)
            sc = [cd[1] for cd in cands]
            pick, nsurv = select_survivor(c_ids, sc, pm, pn, fallback=-1)
            if p == "early":  # count once per item, not per placement
                c["n_surv_items"] += nsurv > 0
                c["fallback"] += nsurv == 0
            chosen = cands[pick][0] if pick >= 0 else g_ans
            filt[p]["ok"] += chosen == ans
            scm = [cd[1] / max(1, len(cd[0])) for cd in cands]
            pickm, _ = select_survivor(c_ids, scm, pm, pn, fallback=-1)
            filt[p]["ok_mean"] += (cands[pickm][0] if pickm >= 0 else g_ans) == ans
            for r in range(args.k):
                ok = digit_sum_ok(c_ids[r], pm, pn)
                hp["fr"] += (not ok) and r in corr           # false reject
                hp["miss"] += ok and r not in corr            # audit passed junk
            hp["slip_n"] += 1
            hp["slip"] += not digit_sum_ok(slip, pm, pn)
            if transp is not None:
                hp["transp_n"] += 1
                hp["transp"] += not digit_sum_ok(transp, pm, pn)
            if p == "early":
                o["filt"] += chosen == ans
                o["hw"] += hw
                o["hw_dw"] += hw and not g_ok
    row = {"n": c["n"], "greedy": c["greedy"] / c["n"],
           "oracle": c["oracle"] / c["n"], "n_dw": c["n_dw"],
           "n_corr_cand": c["n_corr_cand"], "n_cand": c["n_cand"],
           "surv_items": c["n_surv_items"] / c["n"],
           "fallback": c["fallback"] / c["n"]}
    for p in ("early", "final"):
        hp = head[p]
        if not preds:
            break
        row[f"m9_{p}"] = hp["m9"] / c["n"]
        row[f"n11_{p}"] = hp["n11"] / c["n"]
        row[f"filt_{p}"] = filt[p]["ok"] / c["n"]
        row[f"filtmean_{p}"] = filt[p]["ok_mean"] / c["n"]
        row[f"fr_{p}"] = hp["fr"] / max(1, c["n_corr_cand"])
        row[f"miss_{p}"] = hp["miss"] / max(1, c["n_cand"] - c["n_corr_cand"])
        row[f"p_hw_{p}"] = hp["hw"] / c["n"]
        row[f"p_hw_dw_{p}"] = hp["hw_dw"] / max(1, c["n_dw"])
        row[f"ratio_{p}"] = row[f"p_hw_dw_{p}"] / max(1e-9, row[f"p_hw_{p}"])
        # corrupted-candidate discrimination with the TRAINED heads (ARCH test)
        row[f"catch_slip_{p}"] = hp["slip"] / max(1, hp["slip_n"])
        row[f"catch_transp_{p}"] = hp["transp"] / max(1, hp["transp_n"])
    for op, tag in (("+", "add"), ("*", "mul")):
        o = by_op[op]
        row[f"greedy_{tag}"] = o["greedy"] / max(1, o["n"])
        row[f"oracle_{tag}"] = o["oracle"] / max(1, o["n"])
        if preds:
            row[f"filt_{tag}"] = o["filt"] / max(1, o["n"])
            row[f"ratio_{tag}"] = ((o["hw_dw"] / max(1, o["dw"])) /
                                   max(1e-9, o["hw"] / max(1, o["n"])))
    return row


def ratio_of(rows, p):
    """Pooled independence ratio: P(head wrong|digits wrong) / P(head wrong)."""
    n = sum(r["n"] for r in rows)
    hw = sum(r["p_hw_" + p] * r["n"] for r in rows)
    dw = sum(r["n_dw"] for r in rows)
    hwdw = sum(r["p_hw_dw_" + p] * r["n_dw"] for r in rows)
    if dw < 1 or n < 1:
        return float("nan"), dw
    return (hwdw / dw) / max(1e-9, hw / n), dw


def verdict(results):
    A = [r for _, r in results["audit"]]
    C = [r for _, r in results["ctl"]]
    mean = lambda xs: sum(xs) / max(1, len(xs))
    g = mean([r["greedy"] for r in A])
    m9 = mean([r["m9_early"] for r in A])
    fe = mean([r["filt_early"] for r in A])
    ff = mean([r["filt_final"] for r in A])
    orc = mean([r["oracle"] for r in A])
    fr = sum(r["fr_early"] * r["n_corr_cand"] for r in A) / \
        max(1, sum(r["n_corr_cand"] for r in A))
    rat_e, n_dw = ratio_of(A, "early")
    rat_f, _ = ratio_of(A, "final")
    stats = {"greedy": g, "ctl_greedy": mean([r["greedy"] for r in C]),
             "oracle": orc, "filt_early": fe, "filt_final": ff,
             "m9_early": m9, "m9_final": mean([r["m9_final"] for r in A]),
             "n11_early": mean([r["n11_early"] for r in A]),
             "n11_final": mean([r["n11_final"] for r in A]),
             "false_reject": fr, "ratio_early": rat_e, "ratio_final": rat_f,
             "n_dw": n_dw}
    if g < 0.05:  # precondition: nothing to audit
        return (f"INVALID: greedy {g:.3f} < 0.05 (trunk too weak to audit; "
                f"rerun longer, do not read as KILL)"), stats
    kills, inconc = [], []
    if m9 < 0.85:
        kills.append(f"mod-9 head {m9:.3f} < 0.85")
    if fe - g < 0.05:
        kills.append(f"filtered best-of-8 {fe - g:+.3f} < +0.05 vs greedy")
    if fr > 0.15:
        kills.append(f"false-reject {fr:.1%} > 15%")
    if n_dw < 20:
        inconc.append(f"independence unmeasured ({n_dw} rows with wrong digits)")
    elif rat_e > 2.0:
        kills.append(f"correlated errors: ratio {rat_e:.2f}x > 2x")
    v = ("KILL: " + "; ".join(kills)) if kills else (
        "INCONCLUSIVE: " + "; ".join(inconc) if inconc else "PASS")
    return v, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--em", type=int, default=1, help="early m^ block index")
    ap.add_argument("--en", type=int, default=2, help="early n^ block index")
    ap.add_argument("--lam", type=float, default=0.1)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--max_new", type=int, default=10)
    ap.add_argument("--max_len", type=int, default=4,
                    help="operand digit-length cap (2 = the mix where the "
                         "residue head is provably learnable at lam=0.1)")
    ap.add_argument("--eval_n", type=int, default=180)
    ap.add_argument("--out", default="logs/s2_tiny.json")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(args.device)
    t0 = time.time()
    cr = selftest()
    print(f"host audit selftest OK: single-slip catch m9={cr['slip']['m9']:.3f} "
          f"n11={cr['slip']['n11']:.3f} joint={cr['slip']['joint']:.3f} | "
          f"transposition m9={cr['transp']['m9']:.3f} n11={cr['transp']['n11']:.3f} "
          f"| gold pass {cr['gold']['joint']:.3f}")
    print(f"s2_tiny: device={args.device} steps={args.steps} seeds={args.seeds} "
          f"batch={args.batch} k={args.k} temp={args.temp} eval_n={args.eval_n} "
          f"early=(m^@{args.em},n^@{args.en}) max_len={args.max_len} lam={args.lam}")
    if args.lam < 0.5 and args.max_len > 2:
        print("WARNING: measured on this harness, lam<0.5 with >=3-digit operands "
              "leaves the residue head at CHANCE (m9 ~0.12-0.16 over 3 seeds while "
              "the trunk reaches 0.98 token-acc) -> kill (i) will fire for an "
              "OPTIMIZATION reason. Use --max_len 2 or raise --lam before reading "
              "kill (i) as evidence about S2.", flush=True)
    items = build_eval(args.eval_n, cells=cells_for(args.max_len))
    results = {"audit": [], "ctl": []}
    for si in range(args.seeds):
        seed = 4000 + si
        for arm in ("audit", "ctl"):
            model, he, hf = train_arm(arm, seed, args, dev)
            row = evaluate(model, he, hf, items, args, dev, seed)
            results[arm].append((seed, row))
            if arm == "audit":
                print(f"[{arm} seed={seed}] greedy={row['greedy']:.3f} "
                      f"filtE={row['filt_early']:.3f} filtF={row['filt_final']:.3f} "
                      f"oracle={row['oracle']:.3f} | m9 E/F="
                      f"{row['m9_early']:.3f}/{row['m9_final']:.3f} n11 E/F="
                      f"{row['n11_early']:.3f}/{row['n11_final']:.3f} | "
                      f"frE={row['fr_early']:.1%} ratio E/F="
                      f"{row['ratio_early']:.2f}/{row['ratio_final']:.2f} "
                      f"missE={row['miss_early']:.1%} "
                      f"({time.time()-t0:.0f}s)", flush=True)
            else:
                print(f"[{arm} seed={seed}] greedy={row['greedy']:.3f} "
                      f"oracle={row['oracle']:.3f} ({time.time()-t0:.0f}s)",
                      flush=True)
    v, stats = verdict(results)
    print(f"=== verdict: {v} ===")
    print(f"    greedy {stats['greedy']:.3f} (ctl {stats['ctl_greedy']:.3f}) | "
          f"filt early {stats['filt_early']:.3f} final {stats['filt_final']:.3f} | "
          f"oracle {stats['oracle']:.3f}")
    print(f"    m9 early {stats['m9_early']:.3f} final {stats['m9_final']:.3f} | "
          f"n11 early {stats['n11_early']:.3f} final {stats['n11_final']:.3f} | "
          f"false-reject {stats['false_reject']:.1%} | ratio early "
          f"{stats['ratio_early']:.2f}x final {stats['ratio_final']:.2f}x")
    os.makedirs("logs", exist_ok=True)
    json.dump({"args": vars(args), "results": results, "verdict": v,
               "stats": stats, "catch_rates": cr,
               "elapsed_s": time.time() - t0}, open(args.out, "w"), indent=1)
    print(f"wrote {args.out} ({time.time()-t0:.0f}s total)")


if __name__ == "__main__":
    main()
