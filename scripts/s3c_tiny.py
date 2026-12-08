"""Tiny-scale S3c validation: can supervised sparse writes + gated content
reads survive filler?

S3 (DeltaSlot, single write-gated delta matrix) was KILLED 2026-12-07: the slot
learned to write, then HURT -- ~300 filler tokens/seq at g_neg 0.03-0.12 swamped
8 facts, and the mem-only arm (frozen backbone) lost to the full-model control.
S3c keeps the same store/capacity and changes only what that run's own
follow-up named:
  (1) CO-FINETUNE backbone+slot (both arms finetune all params, identical
      steps/data/lr) -- removes the frozen-backbone confound;
  (2) WRITE SUPERVISION as a curriculum: class-balanced BCE (pos_weight) on
      needle labels + explicit L1 on negative writes (ramped) + gate
      temperature 1 -> 0.25 (near-binary gate);
  (3) READ PATH content-addressed and gated: k and q RMS-normalized
      (symmetric cosine-like addressing, learned address bias), read
      r = S q is scaled by a supervised read gate (1 on key/answer tokens,
      0 elsewhere). No positional/recency term exists in the read.

Task code is IMPORTED from scripts/s3_tiny.py (gen_batch/masked_tgt/evaluate/
run_base/run_ctl_finetune) -- never forked. Mechanism lives in
procai.torch_model.DeltaSlotC (additive; S3's DeltaSlot is untouched).

Pre-registered rules (8 seeds; docs/ARCH_V4.md S3c):
  INVALID floor: mean control in-window < 0.50 (task not learned -> INVALID,
                 rerun longer; never read as KILL).
  KILL (i)   beyond-window gain (S3c - control) < +10pp;
  KILL (ii)  gate unhealthy: write AUC < 0.80 or read AUC < 0.70 or
             mean g_neg > 0.10 after the curriculum;
  KILL (iii) write SNR < 1.0: g_pos*n_fact / (g_neg*n_filler) -- filler write
             mass >= fact write mass is the exact S3 failure mechanism;
  KILL (iv)  in-window drop (control - S3c) > 3pp;
  KILL (v)   gain > 0 on < 6/8 seeds (KH-1: no hero seeds).
Reported, not killed on: gates-zeroed ablation (off_by) -- memory net-negative
if off_by > mem_by.

Usage:
  Parity:    .venv/bin/python scripts/s3c_tiny.py --parity
  CPU smoke: .venv/bin/python scripts/s3c_tiny.py --steps 40 --ft_steps 40 \
                 --seeds 2 --batch 8 --eval_seqs 16 --eval_batch 8
  GPU run:   .venv/bin/python scripts/s3c_tiny.py  # 3000 + 2x2000 steps, 8 seeds
  Resume:    same command + --resume  # skips seeds already in --out (exact)
  Compile:   add --compile  # same math via inductor; failure is fatal, mode is printed

Checkpoints: --out is rewritten atomically after every seed; a restart
loses at most the in-progress seed. Resume is exact: every seed's RNG is
a pure function of its seed number and eval batches are fixed erng(4242),
so skipped seeds would have produced bit-identical rows.
"""

import argparse
import json
import os
import random
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "src"))
sys.path.insert(0, _HERE)

import torch
import torch.nn.functional as F

from procai.torch_model import DeltaSlotC, ProcLMv2
from s3_tiny import (T, VOCAB, WIN, evaluate, gen_batch, masked_tgt, run_base,
                     run_ctl_finetune)


# --------------------------------------------------------------------------- #
# supervision derived from the task labels (free, no task-code fork)
# --------------------------------------------------------------------------- #
def read_labels(ans, L):
    """Read gate is 1 on the query-key token (the read that predicts the
    answer) and on the answer token, 0 elsewhere. [B,L] float."""
    lab = torch.zeros(len(ans), L)
    for bi, gold in enumerate(ans):
        for p in gold:          # p = answer position in the full sequence
            lab[bi, p - 1] = 1.0
            if p < L:
                lab[bi, p] = 1.0
    return lab


def wbce(g, lab, pos_weight=5.0):
    """Class-balanced BCE on gate probabilities (positives are ~2% of tokens)."""
    g = g.clamp(1e-6, 1.0 - 1e-6)
    w = 1.0 + (pos_weight - 1.0) * lab
    return -(w * (lab * g.log() + (1.0 - lab) * (1.0 - g).log())).mean()


# --------------------------------------------------------------------------- #
# arms
# --------------------------------------------------------------------------- #
def run_s3c_finetune(model, opt, steps, batch, seed, dev, args):
    """Co-finetune backbone+slot with the write/read curriculum."""
    rng = random.Random(seed)
    model.train()
    for step in range(steps):
        ids, ans, facts = gen_batch(batch, rng)
        b, tgt = masked_tgt(ids, ans, dev)
        L = b.shape[1] - 1
        wlab = torch.tensor(facts, device=dev, dtype=torch.float)[:, :L]
        rlab = read_labels(ans, L).to(dev)
        frac = step / max(1, steps - 1)
        model.mem.tau.fill_(1.0 - 0.75 * min(1.0, frac / args.tau_frac))
        model.mem.tau_r.copy_(model.mem.tau)
        lam_sp = args.lam_sparse * min(1.0, frac / args.sparse_frac)
        opt.zero_grad()
        logits, wg, _, _ = model.forward_mem(b[:, :-1])
        rg = model.mem.last_read
        ce = F.cross_entropy(logits.reshape(-1, VOCAB), tgt.reshape(-1),
                            ignore_index=-100)
        aux_w = wbce(wg, wlab, args.pos_weight)
        aux_r = F.binary_cross_entropy(rg.clamp(1e-6, 1.0 - 1e-6), rlab)
        l1_neg = (wg * (1.0 - wlab)).mean()
        loss = ce + args.lam_aux * (aux_w + 0.2 * aux_r) + lam_sp * l1_neg
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters()
                                       if p.requires_grad], 1.0)
        opt.step()
    return model


# --------------------------------------------------------------------------- #
# measurement
# --------------------------------------------------------------------------- #
def auc(score, label):
    pos, neg = score[label > 0.5], score[label <= 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = torch.argsort(torch.cat([pos, neg]))
    ranks = torch.empty_like(order, dtype=torch.float)
    ranks[order] = torch.arange(1, len(order) + 1, dtype=torch.float)
    n1, n0 = len(pos), len(neg)
    return float((ranks[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


@torch.no_grad()
def gate_stats(model, batches, dev):
    model.eval()
    gs, rs, ws, rls = [], [], [], []
    for ids, ans, facts in batches:
        b = torch.tensor(ids, device=dev)
        _, wg, _, _ = model.forward_mem(b)
        gs.append(wg.cpu())
        rs.append(model.mem.last_read.cpu())
        ws.append(torch.tensor(facts).float())
        rls.append(read_labels(ans, b.shape[1]))
    g = torch.cat(gs).reshape(-1)
    r = torch.cat(rs).reshape(-1)
    w = torch.cat(ws).reshape(-1)
    rl = torch.cat(rls).reshape(-1)
    gp, gn = float(g[w > 0.5].mean()), float(g[w <= 0.5].mean())
    n_f, n_n = float(w.sum()), float((1 - w).sum())
    return {"gmean": float(g.mean()), "gpos": gp, "gneg": gn,
            "auc_w": auc(g, w), "auc_r": auc(r, rl),
            "rpos": float(r[rl > 0.5].mean()), "rneg": float(r[rl <= 0.5].mean()),
            "snr": (gp * n_f) / max(1e-6, gn * n_n)}


# --------------------------------------------------------------------------- #
# crash-safe checkpointing (per-seed; resume is exact, see module docstring)
# --------------------------------------------------------------------------- #
_RESUME_KEYS = ("steps", "ft_steps", "batch", "lr", "ft_lr", "eval_seqs",
                "eval_batch", "lam_aux", "lam_sparse", "pos_weight",
                "tau_frac", "sparse_frac", "v")


def _save_out(args, results, verdict_str, t0, complete):
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    tmp = args.out + ".tmp"
    with open(tmp, "w") as f:
        json.dump({"args": vars(args), "results": results,
                   "verdict": verdict_str, "elapsed_s": time.time() - t0,
                   "complete": complete}, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, args.out)  # atomic: readers see old or new, never torn


def _load_resume(args):
    """Rows already done, or LOUD exit(2) on mismatch (never silent)."""
    try:
        with open(args.out) as f:
            ckpt = json.load(f)
    except FileNotFoundError:
        print(f"RESUME: {args.out} not found, starting fresh", flush=True)
        return []
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        print(f"RESUME REFUSED: {args.out} is corrupt ({e}); delete/rename it "
              f"or drop --resume", flush=True)
        sys.exit(2)
    try:
        rows = [(s, r) for s, r in ckpt["results"]]
    except (KeyError, TypeError, ValueError):
        print(f"RESUME REFUSED: {args.out} has no valid results list",
              flush=True)
        sys.exit(2)
    saved, now = ckpt.get("args", {}), vars(args)
    bad = [k for k in _RESUME_KEYS if saved.get(k) != now.get(k)]
    if bad:
        detail = ", ".join(f"{k} (saved {saved.get(k)} vs now {now.get(k)})"
                           for k in bad)
        print(f"RESUME REFUSED: training args differ: {detail}; delete "
              f"{args.out} or rerun without --resume", flush=True)
        sys.exit(2)
    want = {3000 + si for si in range(args.seeds)}
    kept = [(s, r) for s, r in rows if s in want]
    if len(kept) < len(rows):
        print(f"RESUME: ignoring {len(rows) - len(kept)} saved seeds outside "
              f"--seeds {args.seeds}", flush=True)
    print(f"RESUMED: {len(kept)} seeds loaded from {args.out}, "
          f"{args.seeds - len(kept)} to run", flush=True)
    return kept


def maybe_compile(model, args, use_mem, tag):
    """Wrap forward (+forward_mem) in torch.compile, or return as-is.

    torch.compile(model) only compiles forward(); the mem arm calls
    forward_mem, which must be wrapped separately (side attributes like
    last_read still work: dynamo replays the module mutation).
    A --compile failure is FATAL (exit 3): running eager under a compile
    flag would mislabel every timed number.

    NOTE (2026-12-08, measured): inductor never finishes the first graph
    on S3c (stuck >7 min on CUDA, >10 min on CPU): the 320-step Python
    scan/mem loops unroll into giant graphs. Flag kept for future
    loop-free models; do not use for S3c runs.
    """
    if not args.compile:
        return model
    try:
        model = torch.compile(model)
        if use_mem:
            model.forward_mem = torch.compile(model.forward_mem)
    except Exception as e:
        print(f"COMPILE FATAL: torch.compile({tag}) failed ({e}); refusing "
              f"to run eager under --compile", flush=True)
        sys.exit(3)
    return model


# --------------------------------------------------------------------------- #
# pre-registered verdict
# --------------------------------------------------------------------------- #
def verdict(results):
    mean = lambda xs: sum(xs) / max(1, len(xs))
    ctl_in = mean([r["ctl_in"] for _, r in results])
    if ctl_in < 0.50:  # precondition: the task itself must be learned
        return (f"INVALID: control in-window {ctl_in:.3f} < 0.50 (task not "
                f"learned; rerun longer -- do not read as KILL)"), ctl_in
    gain = mean([r["mem_by"] - r["ctl_by"] for _, r in results])
    gain_n = sum(1 for _, r in results if r["mem_by"] > r["ctl_by"])
    kills = []
    if gain < 0.10:
        kills.append(f"beyond gain {gain:+.3f} < +0.10")
    aw, gn, ar = mean([r["auc_w"] for _, r in results]), \
        mean([r["gneg"] for _, r in results]), mean([r["auc_r"] for _, r in results])
    if aw < 0.80 or gn > 0.10 or ar < 0.70:
        kills.append(f"gate unhealthy (write AUC {aw:.2f}, g_neg {gn:.3f}, "
                     f"read AUC {ar:.2f})")
    snr = mean([r["snr"] for _, r in results])
    if snr < 1.0:
        kills.append(f"write SNR {snr:.2f} < 1 (filler writes >= fact writes)")
    drop = mean([r["ctl_in"] - r["mem_in"] for _, r in results])
    if drop > 0.03:
        kills.append(f"in-window drop {drop:+.3f} > 3pp")
    if len(results) >= 8 and gain_n < 6:
        kills.append(f"gain>0 on {gain_n}/8 seeds (<6)")
    return (("KILL: " + "; ".join(kills)) if kills else "PASS"), gain


# --------------------------------------------------------------------------- #
# parity / mechanism sanity
# --------------------------------------------------------------------------- #
def parity(dev):
    torch.manual_seed(0)
    d, v = 16, 8
    m = DeltaSlotC(d, v).to(dev)
    H = torch.randn(2, 7, d, device=dev)
    out, g, q, k = m.forward_seq(H)
    assert torch.allclose(out, H, atol=1e-6), "init read must be invisible (Wo=0)"
    assert g.shape == (2, 7) and m.last_read.shape == (2, 7)
    assert q.shape == (2, 7, v) and k.shape == (2, 7, v)
    # delta-rule exactness: one full-strength write, then read the same key back
    m2 = DeltaSlotC(v, v).to(dev)          # d == v so Wo can be identity
    with torch.no_grad():
        m2.Wo.weight.copy_(torch.eye(v))
        m2.Wq.weight.copy_(m2.Wk.weight)   # read key == write key
        m2.Wq.bias.copy_(m2.Wk.bias)
        m2.wg.bias.fill_(50.0)             # g == 1
        m2.wr.bias.fill_(50.0)             # read gate open
        m2.Wv.weight.normal_()
        h = torch.randn(1, 1, v, device=dev)
        out2, _, _, _ = m2.forward_seq(h.repeat(1, 2, 1))  # write t0, read t1
        u0 = m2.Wv(h[:, 0])
        err = (out2[:, 1] - h[:, 0] - u0).abs().max().item()
    assert err < 1e-4, f"delta write/read inexact, max err {err}"
    # end-to-end: at init the whole additive path is bit-equal to the base model
    torch.manual_seed(1)
    lm = ProcLMv2(VOCAB, d=128, layers=4, attn_at=(2,), heads=4, window=WIN).to(dev)
    lm.init_mem(v=32)
    lm.mem = DeltaSlotC(128, 32).to(dev)
    ids = torch.randint(0, VOCAB, (2, T), device=dev)
    with torch.no_grad():
        a = lm(ids)
        b, _, _, _ = lm.forward_mem(ids)
    assert torch.allclose(a, b, atol=1e-5), "forward_mem must equal forward at init"
    print(f"parity OK: init-invisible, delta write/read exact (err {err:.2e}), "
          f"forward_mem == forward at init")


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--ft_steps", type=int, default=2000)
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--ft_lr", type=float, default=1e-3)
    ap.add_argument("--eval_seqs", type=int, default=128)
    ap.add_argument("--eval_batch", type=int, default=32)
    ap.add_argument("--lam_aux", type=float, default=1.0)
    ap.add_argument("--lam_sparse", type=float, default=2.0)
    ap.add_argument("--pos_weight", type=float, default=5.0)
    ap.add_argument("--tau_frac", type=float, default=0.5)
    ap.add_argument("--sparse_frac", type=float, default=0.3)
    ap.add_argument("--v", type=int, default=32)
    ap.add_argument("--out", default="logs/s3c_tiny.json")
    ap.add_argument("--resume", action="store_true",
                    help="skip seeds already saved in --out (exact)")
    ap.add_argument("--compile", action="store_true",
                    help="torch.compile all arms (same math, faster steps)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--parity", action="store_true")
    args = ap.parse_args()
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(args.device)
    if args.parity:
        parity(dev)
        return
    t0 = time.time()
    print(f"s3c_tiny: device={args.device} steps={args.steps}+{args.ft_steps} "
          f"seeds={args.seeds} v={args.v} pos_w={args.pos_weight} "
          f"lam_sparse={args.lam_sparse}", flush=True)
    print(f"COMPILE MODE: "
          f"{'inductor (torch.compile, default)' if args.compile else 'eager (no torch.compile)'}",
          flush=True)
    erng = random.Random(4242)
    eval_batches = [gen_batch(args.eval_batch, erng)
                    for _ in range(max(1, args.eval_seqs // args.eval_batch))]
    results = []
    if args.resume:
        results = _load_resume(args)
    elif os.path.exists(args.out):
        print(f"NOTE: {args.out} exists and --resume not given; it will be "
              f"overwritten seed by seed", flush=True)
    done = {s for s, _ in results}
    for si in range(args.seeds):
        seed = 3000 + si
        if seed in done:
            continue
        torch.manual_seed(seed)
        base = ProcLMv2(VOCAB, d=128, layers=4, attn_at=(2,), heads=4, window=WIN).to(dev)
        base = maybe_compile(base, args, False, "base")
        _t = time.time()
        run_base(base, torch.optim.AdamW(base.parameters(), lr=args.lr),
                 args.steps, args.batch, seed, dev)
        t_base = time.time() - _t
        sd = {k: v.cpu().clone() for k, v in base.state_dict().items()}
        # arm A: S3c -- co-finetune backbone + DeltaSlotC
        torch.manual_seed(seed + 1)
        ma = ProcLMv2(VOCAB, d=128, layers=4, attn_at=(2,), heads=4, window=WIN)
        ma.load_state_dict(sd, strict=False)
        ma.init_mem(v=args.v)
        ma.mem = DeltaSlotC(128, args.v).to(dev)
        ma.to(dev)
        ma = maybe_compile(ma, args, True, "s3c-arm")
        _t = time.time()
        run_s3c_finetune(ma, torch.optim.AdamW(ma.parameters(), lr=args.ft_lr),
                         args.ft_steps, args.batch, seed, dev, args)
        t_fta = time.time() - _t
        # arm B: full-model no-mem control, identical steps/data
        torch.manual_seed(seed + 2)
        mb = ProcLMv2(VOCAB, d=128, layers=4, attn_at=(2,), heads=4, window=WIN).to(dev)
        mb.load_state_dict(sd, strict=False)
        mb = maybe_compile(mb, args, False, "ctl-arm")
        _t = time.time()
        run_ctl_finetune(mb, torch.optim.AdamW(mb.parameters(), lr=args.ft_lr),
                         args.ft_steps, args.batch, seed, dev)
        t_ftb = time.time() - _t
        _t = time.time()
        ain, aby = evaluate(ma, eval_batches, dev, True)
        bin_, bby = evaluate(mb, eval_batches, dev, False)
        gs = gate_stats(ma, eval_batches, dev)
        # mechanism check: same weights, writes disabled (expect base-like)
        with torch.no_grad():
            b0 = ma.mem.wg.bias.clone()
            ma.mem.wg.bias.fill_(-50.0)
        _, off_by = evaluate(ma, eval_batches, dev, True)
        with torch.no_grad():
            ma.mem.wg.bias.copy_(b0)
        t_eval = time.time() - _t
        row = {"mem_in": ain, "mem_by": aby, "ctl_in": bin_, "ctl_by": bby,
               "off_by": off_by, "base_s": round(t_base, 1),
               "fta_s": round(t_fta, 1), "ftb_s": round(t_ftb, 1),
               "eval_s": round(t_eval, 1), **gs}
        results.append((seed, row))
        print(f"[seed={seed}] s3c in={ain:.3f} beyond={aby:.3f} | ctl in={bin_:.3f} "
              f"beyond={bby:.3f} | off={off_by:.3f} | g {gs['gmean']:.3f} "
              f"(pos {gs['gpos']:.2f}/neg {gs['gneg']:.3f}) SNR {gs['snr']:.2f} "
              f"aucW {gs['auc_w']:.2f} aucR {gs['auc_r']:.2f} "
              f"tB={t_base:.0f}s tA={t_fta:.0f}s tC={t_ftb:.0f}s tE={t_eval:.0f}s "
              f"({time.time() - t0:.0f}s)", flush=True)
        _save_out(args, sorted(results), "INCOMPLETE", t0, False)
    results = sorted(results)
    v, gain = verdict(results)
    tag = "" if args.seeds >= 8 else "  [SMOKE: n<8, verdict not read]"
    print(f"=== verdict: {v} (beyond gain {gain:+.3f}) ==={tag}")
    _save_out(args, results, v, t0, True)
    print(f"wrote {args.out} ({time.time() - t0:.0f}s total)")


if __name__ == "__main__":
    main()
