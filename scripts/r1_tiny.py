"""Tiny-scale S1 companion arm: does latent depth substitute for emitted scratch?

R1 loop-for-DEPTH (ARCH_V4 S1): ONE horizontal scan per sequence (H frozen),
then each position iterates the shared channel MLP K times, re-adding the loop
input h0 every iteration (R2 input injection). Zero new params: pure weight
reuse. K=1 IS the base model (bit-exact, asserted at startup); arms K=2 / K=4
vs the K=1 control, paired init + paired data, 8 seeds.

Task, data and scorers are pv_tiny's, imported (not forked): symbolic add/sub,
train operands <=999 (50/50 direct rows and ones-first column traces), test
fresh in-range + 4-6-digit OOD. R1 has no significance input, so pv_tiny's s
providers are not threaded into the model here (the PVG biases stay zero-init
and untrained); depth is the only variable between arms. TF = teacher-forced
digit accuracy given the gold prefix (computation without emission) - it
separates "can compute OOD columns" from "can assemble/emit long traces".

Pre-registered kills per arm (ARCH_V4 S1 loop arm):
  (i) 4-6-digit TF-OOD gain < +5pp over K=1;
  (ii) in-range column exact drop > 3pp;
  (iii) INVALID if the K=1 control's in-range column exact < 0.50 (task not
        learned -> no gain is measurable; not a KILL).
Overall: PASS if at least one arm passes (i)+(ii), else KILL.

Usage:
  CPU smoke: .venv/bin/python scripts/r1_tiny.py --steps 30 --seeds 2 --batch 8 --eval_n 8
  GPU run:   .venv/bin/python scripts/r1_tiny.py  # 4000 steps, 8 seeds
"""

import argparse
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)                                  # pv_tiny (task code)
sys.path.insert(0, os.path.join(HERE, "..", "src"))       # procai

import torch
import torch.nn.functional as F
from pv_tiny import (
    PAD,
    VOCAB,
    exact_after_A,
    exact_direct,
    gen_row,
    is_digit,
    partial_after_A,
)

from procai.torch_model import ProcLMv2

KS_DEFAULT = "1,2,4"


def build_model(dev):
    return ProcLMv2(VOCAB, d=128, layers=4, attn_at=(2,), heads=4,
                    window=64).to(dev)


def parity_check(dev):
    """R1 mechanism parity: K=1 must equal the base forward bit-exactly.

    Same ops in the same order (depth_loop recomputes the block's h/readout
    from the frozen H, then applies the MLP residual once), so the check is
    torch.equal, not a tolerance.
    """
    torch.manual_seed(0)
    m = ProcLMv2(VOCAB, d=32, layers=4, attn_at=(2,), heads=2, window=8).to(dev)
    ids = torch.randint(0, VOCAB, (2, 24), device=dev)
    m.eval()
    with torch.no_grad():
        base = m(ids)
        r1 = m.forward_r1(ids, 1)
    d = (base - r1).abs().max().item()
    eq = torch.equal(base, r1)
    print(f"parity: K=1 vs base max|diff|={d:.3e} torch.equal={eq}")
    assert eq, f"K=1 must equal base bit-exactly (max|diff|={d:.3e})"
    return d


@torch.no_grad()
def generate_r1(model, prompt, K, dev, n):
    """Greedy generation under the R1 depth path: one forward_r1 per emitted
    token (prefix rerun - forward_r1 is the only R1 path)."""
    ids = list(prompt)
    out = []
    for _ in range(n):
        lg = model.forward_r1(torch.tensor([ids], device=dev), K)
        t = int(lg[0, -1].argmax())
        out.append(t)
        ids.append(t)
        if t == PAD:
            break
    return out


def teacher_forced_digits_r1(model, prompt, comp, K, dev):
    """pv_tiny's TF metric, on the R1 path: score each gold completion digit
    from the prefix before it (computation without emission)."""
    logits = model.forward_r1(torch.tensor([prompt + comp], device=dev), K)
    pred = logits[0].argmax(-1).tolist()
    ok = tot = 0
    for j, t in enumerate(comp):
        if is_digit(t):
            tot += 1
            ok += pred[len(prompt) + j - 1] == t
    return ok / max(1, tot)


@torch.no_grad()
def evaluate_r1(model, n, lo, hi, K, dev, tag=""):
    """pv_tiny's eval protocol (same RNG tags 999/777, same rows) with the R1
    forward: exact column/direct generation + partial credit + TF digits."""
    rng = random.Random(999 if tag == "ood" else 777)
    res = {"col": [], "dir": [], "part": [], "tf": []}
    for _ in range(n):
        for column in (True, False):
            prompt, comp, ans, sub = gen_row(rng, lo, hi, column)
            if column:
                out = generate_r1(model, prompt, K, dev, 80)
                res["col"].append((exact_after_A(out, ans), sub))
                res["part"].append(partial_after_A(out, ans, comp) + (sub,))
                res["tf"].append((teacher_forced_digits_r1(model, prompt, comp, K, dev), sub))
            else:
                out = generate_r1(model, prompt, K, dev, 10)
                res["dir"].append((exact_direct(out, ans), sub))
    return res


def verdict(results):
    """Pre-registered kills on seed means. results: {K: [(seed, row)]}."""
    mean = lambda xs: sum(xs) / max(1, len(xs))
    col_in = {K: mean([r["col_in"] for _, r in results[K]]) for K in results}
    tf_ood = {K: mean([r["tf_ood"] for _, r in results[K]]) for K in results}
    learn = col_in[1]  # control must have learned the task for any gain to read
    arms = {}
    for K in sorted(results):
        if K == 1:
            continue
        gain = tf_ood[K] - tf_ood[1]
        drop = col_in[1] - col_in[K]
        kills = []
        if gain < 0.05:
            kills.append(f"4-6 TF-OOD gain {gain:+.3f} < +0.05")
        if drop > 0.03:
            kills.append(f"in-range col drop {drop:+.3f} > 3pp")
        arms[K] = {"gain_tf_ood": gain, "col_in_drop": drop, "kill": kills,
                   "verdict": "KILL" if kills else "PASS"}
    if learn < 0.50:
        overall = (f"INVALID: control in-range col {learn:.2f} < 0.50 "
                   f"(task not learned; rerun longer/bigger, not a KILL)")
    elif any(a["verdict"] == "PASS" for a in arms.values()):
        overall = "PASS"
    else:
        overall = "KILL: no arm beats K=1 on 4-6 TF-OOD with in-range held"
    return overall, arms, col_in, tf_ood


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--eval_n", type=int, default=100)
    ap.add_argument("--ks", default=KS_DEFAULT,
                    help="depth iterations to scan; 1 (control) required")
    ap.add_argument("--out", default="logs/r1_tiny.json")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--skip-parity", action="store_true")
    args = ap.parse_args()
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(args.device)
    ks = [int(k) for k in args.ks.split(",")]
    assert 1 in ks and all(k >= 1 for k in ks), f"ks needs the K=1 control: {ks}"
    t0 = time.time()
    print(f"r1_tiny: device={args.device} steps={args.steps} seeds={args.seeds} "
          f"batch={args.batch} K={ks}", flush=True)
    if not args.skip_parity:
        parity_check(dev)

    results = {K: [] for K in ks}
    for si in range(args.seeds):
        seed = 2000 + si
        for K in ks:
            torch.manual_seed(seed)  # paired init: identical weights across arms
            model = build_model(dev)
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
            rng = random.Random(seed)  # paired data: identical rows across arms
            model.train()
            for step in range(args.steps):
                rows, plens = [], []
                for _ in range(args.batch):
                    prompt, comp, _, _ = gen_row(rng, 0, 999, rng.random() < 0.5)
                    rows.append(prompt + comp)
                    plens.append(len(prompt))
                mx = max(len(r) for r in rows)
                b = torch.tensor([r + [PAD] * (mx - len(r)) for r in rows], device=dev)
                tgt = b[:, 1:].masked_fill(b[:, 1:] == PAD, -100)
                for i, pl in enumerate(plens):
                    if pl > 1:
                        tgt[i, :pl - 1] = -100
                opt.zero_grad()
                logits = model.forward_r1(b[:, :-1], K)
                ce = F.cross_entropy(logits.reshape(-1, VOCAB), tgt.reshape(-1),
                                    ignore_index=-100)
                ce.backward()
                opt.step()
            ev_in = evaluate_r1(model, args.eval_n, 0, 999, K, dev, tag="in")
            ev_ood = evaluate_r1(model, args.eval_n, 1000, 999999, K, dev, tag="ood")
            mean = lambda xs: sum(h for h, _ in xs) / max(1, len(xs))
            row = {"col_in": mean(ev_in["col"]), "col_ood": mean(ev_ood["col"]),
                   "dir_in": mean(ev_in["dir"]), "dir_ood": mean(ev_ood["dir"]),
                   "tf_in": mean(ev_in["tf"]), "tf_ood": mean(ev_ood["tf"]),
                   "part_c_in": sum(c for _, c, _ in ev_in["part"]) / max(1, len(ev_in["part"])),
                   "part_c_ood": sum(c for _, c, _ in ev_ood["part"]) / max(1, len(ev_ood["part"])),
                   "part_d_in": sum(d for d, _, _ in ev_in["part"]) / max(1, len(ev_in["part"])),
                   "part_d_ood": sum(d for d, _, _ in ev_ood["part"]) / max(1, len(ev_ood["part"]))}
            results[K].append((seed, row))
            print(f"[K={K} seed={seed}] in_col={row['col_in']:.3f} ood_col={row['col_ood']:.3f} "
                  f"TF={row['tf_ood']:.2f}/{row['tf_in']:.2f} partC={row['part_c_ood']:.2f}/"
                  f"{row['part_c_in']:.2f} partD={row['part_d_ood']:.2f}/{row['part_d_in']:.2f} "
                  f"dir={row['dir_ood']:.3f}/{row['dir_in']:.3f} ({time.time()-t0:.0f}s)",
                  flush=True)

    v, arms, col_in, tf_ood = verdict(results)
    print("=== seed means ===")
    for K in ks:
        print(f"K={K}: col_in={col_in[K]:.3f} TF_ood={tf_ood[K]:.3f}")
    for K, a in arms.items():
        print(f"K={K}: {a['verdict']} (TF-OOD gain={a['gain_tf_ood']:+.3f}, "
              f"in-drop={a['col_in_drop']:+.3f})"
              + (f" KILL: {'; '.join(a['kill'])}" if a["kill"] else ""))
    print(f"=== verdict: {v} ===")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump({"args": vars(args), "results": results, "verdict": v,
                   "arms": arms, "col_in": col_in, "tf_ood": tf_ood,
                   "elapsed_s": time.time() - t0}, fh)
    print(f"wrote {args.out} ({time.time()-t0:.0f}s total)")


if __name__ == "__main__":
    main()
