"""Tiny-scale validation harness for loop mechanisms: T-Ladder and CPF.

Protocol (pilot-faithful: LoopCore-2 was a FROZEN-backbone fine-tune, and the
n=1 from-scratch calibration showed 2-pass reset stalls at chance from scratch
while both mechanisms learn - so from-scratch cannot serve as the control):
  per seed: train a 1-pass base (d=128 / 4-block: 3 PGLR + 1 SWA w=64, ~1M
  params) with curriculum, then fork frozen-backbone loop fine-tunes
  (freeze_for_loop: core + adapter + U trainable) for modes reset / tlader /
  cpf, all from the same base weights and same fresh adapter init.

Task: synthetic recall with the answer at a PRESCRIBED distance behind the
query; distances = {16,32,48,64} (in-window guardrail) + {96,128,160,192}
(beyond-window: 1.5x/2x/2.5x/3x the attention window).
Sequence mix (T=256, 8 queries/seq, query slots in [208,256)):
  - 70% multi-query associative recall: 8 pairs (k,v), query [Q,k] -> v
  - 30% 2-hop induction: 4 chains [a,b,c], queries [Q1,a] -> b, [Q2,a] -> c
Curriculum (base only): first 40% steps recall-only, all distances in-window.

Configs: (i) base 1-pass, (ii) 2-pass reset (junction-only), (iii) 2-pass
T-Ladder, (iv) 2-pass CPF (+ optional "both"). 8 seeds each (default).

Pre-registered kill rules (on seed MEANS, beyond = beyond-window recall):
  T-Ladder KILL if (iii)-(ii) beyond < +10pp OR beta_sep < 0.5
                  OR in-window drop (ii)-(iii) > 3pp
  CPF KILL      if (iv)-(ii) beyond < +5pp  OR carry -> 0 (< 0.05)
                  OR in-window drop (ii)-(iv) > 2pp

Usage:
  CPU smoke (<5 min):  .venv/bin/python scripts/loop_tiny.py --steps 20 --seeds 2 --batch 8 --ft-steps 10
  GPU validation:      .venv/bin/python scripts/loop_tiny.py
      (defaults: base 6000 steps + 3 x 4000-step forks, 8 seeds, batch 64;
       ~3.5 h on one GPU)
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

from procai.torch_model import ProcLMv2, cosine_lr, freeze_for_loop

# --- task constants ---
T = 256
Q0 = 208          # query region starts here (8 slots x 6 tokens)
NSLOT = 8
Q, Q1, Q2 = 1, 2, 3          # markers: recall, 1-hop, 2-hop
SYM0, NSYM = 4, 24           # symbol pool (keys/values/chain elements)
FIL0 = 68                    # filler range [FIL0, VOCAB)
VOCAB = 512
DIST = [16, 32, 48, 64, 96, 128, 160, 192]  # each used exactly once per seq
DIST_EASY = [12, 20, 28, 36, 44, 52, 60, 64]  # curriculum phase: all in-window
WIN = 64
D_HOP = 0.30  # fraction of full-task sequences that are 2-hop (rest: recall)
PN, CE = 1, 3  # loop geometry: prelude=[0], core=[1,2] (PGLR+SWA), coda=[3]


def _fit_distances(qks, width, rng, dist_set):
    """Assign each query slot a distinct distance from dist_set so the pair/triple
    (width tokens ending at qk-d) lands in [0, Q0) without overlaps. Greedy
    with shuffled slot order; retries whole assignment. Returns {slot: d}."""
    for _ in range(100):
        order = list(range(len(qks)))
        rng.shuffle(order)
        avail = dist_set[:]
        rng.shuffle(avail)
        used, assign, ok = set(), {}, True
        for i in order:
            pick = None
            for d in avail:
                te = qks[i] - d
                span = set(range(te - width + 1, te + 1))
                if min(span) >= 0 and max(span) < Q0 and not span & used:
                    pick = d
                    break
            if pick is None:
                ok = False
                break
            avail.remove(pick)
            assign[i] = pick
            te = qks[i] - pick
            used.update(range(te - width + 1, te + 1))
        if ok:
            return assign
    raise RuntimeError("could not place pairs (rng bug?)")


def gen_sequence(rng, easy=False):
    """One (ids[T], qpos[8], target[8], dist[8]) sample.

    easy=True (curriculum phase 1): recall-only, all distances in-window, so
    the copy circuit forms before the memory test begins. Eval is always the
    full task.
    """
    ids = torch.tensor([rng.randrange(FIL0, VOCAB) for _ in range(T)])
    qks = [Q0 + 6 * i + 1 for i in range(NSLOT)]
    pool = list(range(SYM0, SYM0 + NSYM))
    ds = DIST_EASY if easy else DIST
    qpos, tgt, dist = [], [], []
    if not easy and rng.random() < D_HOP:
        syms = rng.sample(pool, 12)
        assign = _fit_distances(qks, 3, rng, ds)
        for j in range(4):
            a, b, c = syms[3 * j:3 * j + 3]
            for s, (mk, ans) in enumerate(((Q1, b), (Q2, c))):
                i = 2 * j + s
                d = assign[i]
                te = qks[i] - d
                ids[te - 2:te + 1] = torch.tensor([a, b, c])
                ids[qks[i] - 1] = mk
                ids[qks[i]] = a
                ids[qks[i] + 1] = ans
                qpos.append(qks[i])
                tgt.append(ans)
                dist.append(d)
    else:
        keys = rng.sample(pool, 8)
        vals = rng.sample([s for s in pool if s not in keys], 8)
        assign = _fit_distances(qks, 2, rng, ds)
        for i in range(NSLOT):
            d = assign[i]
            te = qks[i] - d
            ids[te - 1:te + 1] = torch.tensor([keys[i], vals[i]])
            ids[qks[i] - 1] = Q
            ids[qks[i]] = keys[i]
            ids[qks[i] + 1] = vals[i]
            qpos.append(qks[i])
            tgt.append(vals[i])
            dist.append(d)
    return (ids,
            torch.tensor(qpos), torch.tensor(tgt), torch.tensor(dist))


def gen_batch(n, rng, easy=False):
    seqs = [gen_sequence(rng, easy) for _ in range(n)]
    return (torch.stack([s[0] for s in seqs]),
            torch.stack([s[1] for s in seqs]),
            torch.stack([s[2] for s in seqs]),
            torch.stack([s[3] for s in seqs]))


@torch.no_grad()
def evaluate(model, eval_batches, device):
    """Returns dict(acc, in, beyond) over fixed eval batches."""
    model.eval()
    tot = inw = inw_ok = bey = bey_ok = 0
    for ids, qp, tgt, dist in eval_batches:
        ids = ids.to(device)
        logits = model(ids)
        at_q = logits[torch.arange(len(ids), device=device).unsqueeze(1),
                      qp.to(device)]
        pred = at_q.argmax(-1).cpu()
        ok = (pred == tgt)
        inw_m = dist <= WIN
        tot += ok.numel()
        inw_ok += ok[inw_m].sum().item()
        inw += inw_m.sum().item()
        bey_ok += ok[~inw_m].sum().item()
        bey += (~inw_m).sum().item()
    model.train()
    return {"acc": (inw_ok + bey_ok) / tot, "in": inw_ok / inw, "beyond": bey_ok / bey}


def build_base(device, seed):
    torch.manual_seed(seed)
    return ProcLMv2(VOCAB, d=128, layers=4, attn_at=(2,), heads=4,
                    window=WIN).to(device)


def build_fork(mode, base_sd, device, seed):
    """Looped model starting from trained base weights + identical fresh
    adapter init across forks of a seed (seed controls init only)."""
    torch.manual_seed(seed)
    m = ProcLMv2(VOCAB, d=128, layers=4, attn_at=(2,), heads=4,
                 window=WIN).to(device)
    m.init_loop(prelude_n=PN, core_end=CE, passes=2, mode=mode)
    backbone = {k: v for k, v in base_sd.items() if not k.startswith("loop_")}
    inc = m.load_state_dict(backbone, strict=False)
    assert not inc.unexpected_keys, inc.unexpected_keys
    assert all(k.startswith("loop_") for k in inc.missing_keys), inc.missing_keys
    freeze_for_loop(m, prelude_n=PN, core_end=CE)
    return m


def mechanism_state(model, cfg):
    """(beta_sep, beta_std, carry, carry_std); Nones where not applicable."""
    if cfg in ("tlader", "both"):
        d = (model.loop_beta_f[1] - model.loop_beta_f[0])
        bs, bstd = d.mean().item(), d.std().item()
    else:
        bs, bstd = None, None
    if cfg in ("cpf", "both"):
        c = torch.sigmoid(model.loop_carry)
        cy, cstd = c.mean().item(), c.std().item()
    else:
        cy, cstd = None, None
    return bs, bstd, cy, cstd


def run_training(model, opt, steps, lr, batch, easy_frac, eval_every,
                 eval_batches, device, cfg, rng_seed):
    """Shared train loop (base pretrain + loop fine-tunes)."""
    rng = random.Random(rng_seed)
    easy_until = int(easy_frac * steps)
    traj = []
    model.train()
    for step in range(1, steps + 1):
        for pg in opt.param_groups:
            pg["lr"] = cosine_lr(step, steps, lr)
        ids, qp, tgt, _ = gen_batch(batch, rng, easy=(step <= easy_until))
        ids = ids.to(device)
        qp, tgt = qp.to(device), tgt.to(device)
        logits = model(ids)
        at_q = logits[torch.arange(len(ids), device=device).unsqueeze(1), qp]
        loss = F.cross_entropy(at_q.reshape(-1, VOCAB), tgt.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        if step % eval_every == 0 or step == steps:
            ev = evaluate(model, eval_batches, device)
            bs, bstd, cy, cstd = mechanism_state(model, cfg)
            traj.append({"step": step, "loss": loss.item(), **ev,
                         "beta_sep": bs, "beta_std": bstd,
                         "carry": cy, "carry_std": cstd})
    return traj


def train_base(seed, args, device, eval_batches):
    model = build_base(device, seed)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    traj = run_training(model, opt, args.steps, args.lr, args.batch,
                        args.easy_frac, args.eval_every, eval_batches,
                        device, "base", 10_000 + seed)
    sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    return {"seed": seed, "n_params": model.n_params(),
            "final": traj[-1], "traj": traj, "sd": sd}


def finetune(mode, base_sd, seed, args, device, eval_batches):
    model = build_fork(mode, base_sd, device, seed)
    tr = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(tr, lr=args.ft_lr, weight_decay=0.01)
    traj = run_training(model, opt, args.ft_steps, args.ft_lr, args.batch,
                        0.0, args.ft_eval_every, eval_batches, device, mode,
                        20_000 + seed)
    return {"seed": seed, "n_trainable": sum(p.numel() for p in tr),
            "final": traj[-1], "traj": traj}


def verdict(results):
    """Pre-registered kill rules on seed means. Returns verdict dict."""
    def mean(cfg, key):
        xs = [r["final"][key] for r in results[cfg]]
        return sum(xs) / len(xs)

    b_in = {c: mean(c, "in") for c in results}
    b_by = {c: mean(c, "beyond") for c in results}
    out = {"means_in": b_in, "means_beyond": b_by}

    if "tlader" in results and "reset" in results:
        d_by = b_by["tlader"] - b_by["reset"]
        d_in = b_in["reset"] - b_in["tlader"]  # >0 means tlader hurt in-window
        bs = sum(r["final"]["beta_sep"] for r in results["tlader"]) / len(results["tlader"])
        kills = []
        if d_by < 0.10:
            kills.append(f"beyond gain {d_by:+.3f} < +0.10")
        if bs < 0.5:
            kills.append(f"beta_sep {bs:.3f} < 0.5 (collapse)")
        if d_in > 0.03:
            kills.append(f"in-window drop {d_in:+.3f} > 0.03")
        out["tlader"] = {"delta_beyond": d_by, "beta_sep": bs,
                         "in_drop": d_in, "kill": kills,
                         "verdict": "KILL" if kills else "PASS"}
    if "cpf" in results and "reset" in results:
        d_by = b_by["cpf"] - b_by["reset"]
        d_in = b_in["reset"] - b_in["cpf"]
        cy = sum(r["final"]["carry"] for r in results["cpf"]) / len(results["cpf"])
        kills = []
        if d_by < 0.05:
            kills.append(f"beyond gain {d_by:+.3f} < +0.05")
        if cy < 0.05:
            kills.append(f"carry {cy:.4f} < 0.05 (->0)")
        if d_in > 0.02:
            kills.append(f"in-window drop {d_in:+.3f} > 0.02")
        out["cpf"] = {"delta_beyond": d_by, "carry": cy, "in_drop": d_in,
                      "kill": kills, "verdict": "KILL" if kills else "PASS"}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=6000, help="base pretrain steps")
    ap.add_argument("--ft-steps", type=int, default=4000, help="loop fine-tune steps")
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-3, help="base lr")
    ap.add_argument("--ft-lr", type=float, default=1e-3, help="fine-tune lr")
    ap.add_argument("--easy-frac", type=float, default=0.4,
                    help="base curriculum phase-1 fraction (recall-only, in-window)")
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--ft-eval-every", type=int, default=500)
    ap.add_argument("--eval-seqs", type=int, default=256)
    ap.add_argument("--eval-batch", type=int, default=64)
    ap.add_argument("--configs", default="base,reset,tlader,cpf",
                    help="subset of base,reset,tlader,cpf,both (base always trains)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="logs/loop_tiny.json")
    args = ap.parse_args()
    device = args.device if args.device != "auto" else \
        ("cuda" if torch.cuda.is_available() else "cpu")
    cfgs = [c.strip() for c in args.configs.split(",")]
    assert set(cfgs) <= {"base", "reset", "tlader", "cpf", "both"}, cfgs

    t0 = time.time()
    print(f"loop_tiny: device={device} base_steps={args.steps} "
          f"ft_steps={args.ft_steps} seeds={args.seeds} batch={args.batch} "
          f"configs={cfgs}", flush=True)
    m0 = build_base("cpu", 0)
    P0 = dict(m0.named_parameters())
    n_adapt = sum(P0[k].numel() for k in
                    ("loop_gate.weight", "loop_gate.bias", "loop_embed0", "loop_embed1"))
    n_extra = sum(P0[k].numel() for k in ("loop_beta_f", "loop_beta_i", "loop_carry"))
    print(f"arch: d=128 L=4 attn@2 w=64 | params total={m0.n_params()} "
          f"(backbone+head={m0.n_params()-n_adapt-n_extra}, "
          f"loop-adapter={n_adapt}, tlader+cpf={n_extra})", flush=True)

    results = {c: [] for c in cfgs}
    for s in range(args.seeds):
        erng = random.Random(50_000 + s)
        eval_batches = [gen_batch(args.eval_batch, erng)
                        for _ in range(args.eval_seqs // args.eval_batch)]
        b = train_base(1000 + s, args, device, eval_batches)
        f = b["final"]
        print(f"[base seed={s}] beyond={f['beyond']:.3f} in={f['in']:.3f} "
              f"acc={f['acc']:.3f} loss={f['loss']:.3f} ({time.time()-t0:.0f}s)",
              flush=True)
        if "base" in results:
            results["base"].append({k: v for k, v in b.items() if k != "sd"})
        for mode in [c for c in cfgs if c != "base"]:
            r = finetune(mode, b["sd"], 1000 + s, args, device, eval_batches)
            results[mode].append(r)
            f = r["final"]
            extra = ""
            if f["beta_sep"] is not None:
                extra += f" beta_sep={f['beta_sep']:.3f}±{f['beta_std']:.3f}"
            if f["carry"] is not None:
                extra += f" carry={f['carry']:.4f}±{f['carry_std']:.4f}"
            print(f"[{mode} seed={s}] beyond={f['beyond']:.3f} in={f['in']:.3f} "
                  f"acc={f['acc']:.3f} loss={f['loss']:.3f}{extra} "
                  f"({time.time()-t0:.0f}s)", flush=True)

    v = verdict(results)
    print("\n=== seed means ===")
    for c in cfgs:
        print(f"{c:8s} beyond={v['means_beyond'][c]:.3f} in={v['means_in'][c]:.3f}")
    print("=== verdicts (pre-registered) ===")
    for k in ("tlader", "cpf"):
        if k in v:
            mech = f"beta_sep={v[k]['beta_sep']:.3f}" if k == "tlader" \
                else f"carry={v[k]['carry']:.4f}"
            print(f"{k}: {v[k]['verdict']} "
                  f"(delta_beyond={v[k]['delta_beyond']:+.3f}, {mech}, "
                  f"in_drop={v[k]['in_drop']:+.3f})"
                  + (f" KILL: {'; '.join(v[k]['kill'])}" if v[k]['kill'] else ""))

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump({"args": vars(args), "elapsed_s": time.time() - t0,
                   "results": results, "verdict": v}, fh)
    print(f"wrote {args.out} ({time.time()-t0:.0f}s total)")


if __name__ == "__main__":
    main()
