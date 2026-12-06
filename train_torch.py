"""Train ProcAI (primary path).

Training runs on CUDA (bf16 mixed precision, fp32 master weights).
CPU inference stays in chat.py / eval.py --device cpu.
Usage:
  .venv/bin/python train_torch.py --resume --steps 2000            # continue from ckpt
  .venv/bin/python train_torch.py --cache_prefix data/train_v3full_bpe_v3_12000 --steps 120000  # v3 shape (full cmd: docs/TRAINING.md)

CPU threads default to 8 on CUDA (data-side ops only).
"""
import argparse
import math
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

import numpy as onp
import torch
import torch.nn.functional as F

from procai.bpe import BPETokenizer
from procai.cachev import has_split, load_split
from procai.data import ensure_fineweb_edu, ensure_best_dataset
from procai.torch_model import ProcLM, ProcLMv2, cosine_lr, cfg_key, model_device


def sample_preview(model, tok, prompt="The history of science shows that ", n=60, temp=0.7):
    try:
        from procai.sample import generate_stateful as _gen
        if not hasattr(model, "forward_step"):
            raise AttributeError
    except (ImportError, AttributeError):
        from procai.sample import generate as _gen
    loop_was_on = getattr(model, "loop_enabled", False)
    if loop_was_on:
        model.loop_enabled = False  # preview is base-path (streaming has no loop yet)
    try:
        was_training = model.training
        text = _gen(model, tok, prompt, n=n, temp=temp, top_k=40, top_p=0.9,
                    rep_penalty=1.15, ctx=512)
        model.train(was_training)
        return text
    finally:
        if loop_was_on:
            model.loop_enabled = True


@torch.no_grad()
def val_loss(model, ids, vocab, batch=16, seqlen=128, batches=20, tail=None,
             bf16_cuda=True, ignore_first=0):
    """Val on a FROZEN val array (same batches every call -> comparable).

    ids must be the frozen val split (separate file, see procai.cachev).
    Legacy fallback: tail=<n> slices the last n tokens (comparable only
    while the underlying file never changes).
    bf16_cuda: autocast val on CUDA (same numbers within noise, 2x less val
    activation memory); CPU val stays fp32 for exact comparability.
    ignore_first: mirror train --loss_ignore_first (drop blind-start positions).
    """
    model.eval()
    dev = model_device(model)
    use_bf16 = bf16_cuda and dev.type == "cuda"
    if tail is not None:
        tail = min(tail, max(seqlen + 1, len(ids) // 2))  # tiny corpora: don't let the tail eat everything
    val = ids[len(ids) - tail:] if tail else ids
    rng = onp.random.default_rng(999)
    N = len(val)
    tot = 0.0
    for _ in range(batches):
        starts = rng.integers(0, N - seqlen - 1, size=batch)
        b = torch.tensor(onp.stack([val[s:s + seqlen] for s in starts]), dtype=torch.long,
                         device=dev)
        if ignore_first:
            b = b[:, ignore_first:]
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=use_bf16):
            logits = model(b[:, :-1])
            tot += F.cross_entropy(logits.float().reshape(-1, vocab),
                                   b[:, 1:].reshape(-1)).item()
    model.train()
    return tot / batches


def opt_state_problems(state):
    """Sanity-check a saved optimizer state_dict -> list of reasons it is
    unusable (empty list = OK).

    Why this exists: the v3 run (2026-09-21) saved AdamW state whose
    exp_avg/exp_avg_sq CONTENTS were swapped - exp_avg_sq held signed
    gradient momentum (~50% negative) instead of squared gradients.
    Loading that state made sqrt(exp_avg_sq) = nan -> nan grads -> nan
    weights within 1 step (reproduced on CPU; matches the 3x nan-at-33010
    incidents). --fresh_opt hid the symptom; this refuses the cause.
    """
    if not isinstance(state, dict):
        return ["not a dict"]
    st = state.get("state")
    if not isinstance(st, dict):
        return ["no state dict"]
    bad = []
    for pid, s in st.items():
        if not isinstance(s, dict):
            bad.append(f"entry {pid} not a dict")
            continue
        for k, v in s.items():
            if not torch.is_tensor(v):
                continue
            if not torch.isfinite(v.float()).all():
                bad.append(f"entry {pid}.{k} non-finite")
            elif k == "exp_avg_sq" and (v < 0).any():
                # squared gradients are >= 0 by definition; negative means the
                # buffer got corrupted (sqrt() of it is nan)
                bad.append(f"entry {pid}.exp_avg_sq has negative values")
            elif k == "step" and (float(v) < 1 or float(v) != int(float(v))):
                bad.append(f"entry {pid}.step={float(v):g} not a positive integer")
        if ("exp_avg" in s) ^ ("exp_avg_sq" in s):
            bad.append(f"entry {pid} has only one of exp_avg/exp_avg_sq")
        if len(bad) >= 5:
            break  # enough evidence, stop walking big tensors
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="fineweb", choices=["fineweb", "hq", "mix"],
                    help="fineweb: 30MB (score>=3); hq: 80MB (score>=4); mix: DCLM+Cosmo+FWE (top tier, Nemotron gated-out)")
    ap.add_argument("--data_path", type=str, default=None,
                    help="explicit dataset txt (e.g. data/mix_v2.txt); overrides --data/--mb path")
    ap.add_argument("--mb", type=int, default=None)
    ap.add_argument("--min_score", type=int, default=None)
    ap.add_argument("--tok_path", default="checkpoints/bpe_v3_12000.json",
                    help="BPE vocab file (fresh vocab: --make_bpe trains one into this path)")
    ap.add_argument("--make_bpe", action="store_true",
                    help="train BPE from the dataset file into --tok_path (no-op if vocab exists there)")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--seqlen", type=int, default=128)
    ap.add_argument("--d", type=int, default=640)
    ap.add_argument("--layers", type=int, default=16)
    ap.add_argument("--tie", action="store_true",
                    help="tie output projection to input embeddings (saves vocab*d "
                         "params for depth/width; new lineage, do not mix with untied ckpts)")
    ap.add_argument("--hybrid", action="store_true",
                    help="ProcLMv2: sliding-window attention recall layers at --attn_at "
                         "(new lineage; --resume from a pure ckpt auto-does surgery: "
                         "shared weights kept, attn fresh, optimizer fresh)")
    ap.add_argument("--attn_at", type=str, default="5,11",
                    help="comma-separated 0-based block positions for attention layers (v3: 5,11)")
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--window", type=int, default=512,
                    help="sliding-window size of hybrid attention layers")
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--optim", default="adamw",
                    choices=["adamw", "muon", "lion", "sophia", "muonclip",
                             "schedulefree", "shampoo"],
                    help="muon: orthogonalized momentum for hidden linears + AdamW for E/U/norms/conv; "
                         "lion: sign(momentum), 1 state (half memory); sophia: Hessian-lite; "
                         "muonclip: muon + update RMS clipping; schedulefree: no LR schedule; "
                         "shampoo: block-diagonal left preconditioning (experimental)")
    ap.add_argument("--bf16", action="store_true",
                    help="mixed precision on CPU (NOT recommended: measured 2.3x slower "
                         "without AVX512-BF16). On CUDA it is auto-enabled.")
    ap.add_argument("--muon_lr", type=float, default=0.02)
    ap.add_argument("--ns_steps", type=int, default=3,
                    help="Newton-Schulz iterations in Muon (validated: 3 beats 5 on "
                         "VAL/hour after the transpose fix; 5 is literature default)")
    ap.add_argument("--ns_bf16", action="store_true",
                    help="Muon NS iteration in bf16 tensor cores (master stays fp32). "
                         "~2x NS speed, needs VAL-parity pilot first.")
    ap.add_argument("--fresh_opt", action="store_true",
                    help="keep weights+step from ckpt but start optimizer fresh "
                         "(deliberately drop momentum; resume already validates "
                         "the saved state and falls back to fresh on its own)")
    ap.add_argument("--warmup", type=int, default=200,
                    help="linear ramp over first N steps of the whole schedule (absolute, "
                         "not restarted on --resume)")
    ap.add_argument("--schedule", default="cosine", choices=["cosine", "wsd"],
                    help="cosine: decay over the run. wsd: stable LR, decay only in the "
                         "last decay_frac of steps (resume-safe for long runs).")
    ap.add_argument("--decay_frac", type=float, default=0.1,
                    help="WSD: fraction of total steps used for final decay to zero")
    ap.add_argument("--loss_ignore_first", type=int, default=0,
                    help="ignore first K positions of each window in loss (blind "
                         "starts without context = gradient noise). 0 = off.")
    ap.add_argument("--mtp", type=int, default=0,
                    help="extra future-token heads sharing one unembedding (0 = off). "
                         "Loss = CE(t+1) + 0.5*CE(t+2) + ... denser signal per token.")
    ap.add_argument("--mtp_style", default="split", choices=["tied", "split"],
                    help="tied: zero new params (interference risk). split: per-head "
                         "Linear adapter + shared unembedding (own capacity, cheap).")
    ap.add_argument("--surprise_keep", type=float, default=1.0,
                    help="train only on the hardest fraction of sequences per batch "
                         "(no-grad selection forward + full step on kept subset). "
                         "1.0 = off. Logged train loss is on the KEPT (harder) subset.")
    ap.add_argument("--accum", type=int, default=1,
                    help="gradient accumulation over batch splits (OOM guard: same "
                         "effective batch with N x less peak activation memory).")
    ap.add_argument("--ce_chunks", type=int, default=8,
                    help="split unembedding+CE over T chunks (less peak RAM at big "
                         "vocab; higher = less peak, same math).")
    ap.add_argument("--ckpt_blocks", action="store_true",
                    help="activation checkpointing per block: recompute (not store) "
                         "activations in backward. ~+20%% step time for much less "
                         "peak activation memory. OOM guard, default off.")
    ap.add_argument("--loop_core", action="store_true",
                    help="LoopCore-2: run core blocks 4-11 T=--loop_T times (shared "
                         "weights) with the gated loop adapter (~2.5k new params). "
                         "Requires --hybrid; pilot uses plain forward() only.")
    ap.add_argument("--loop_freeze", action="store_true",
                    help="with --loop_core: freeze E/nout/blocks 0-3,12-15, train "
                         "core+adapter (+U per spec). Applied BEFORE optimizer build.")
    ap.add_argument("--loop_T", type=int, default=2, choices=[1, 2],
                    help="loop passes (2 = looped pilot; 1 = base-path parity check)")
    ap.add_argument("--ckpt", default="checkpoints/procai_v3.pt")
    ap.add_argument("--stop_at", type=int, default=None,
                    help="end the run at this step while the LR schedule keeps using "
                         "--steps (pilots: probe a long run's stable phase without "
                         "spending the whole run)")
    ap.add_argument("--mix_prefix", type=str, default=None,
                    help="second token source (PREFIX_train.npy, e.g. synthetic tasks): "
                         "each batch row comes from it with probability --mix_frac")
    ap.add_argument("--mix_frac", type=float, default=0.0)
    ap.add_argument("--sched_from", type=int, default=None,
                    help="restart the LR schedule at this step: the schedule sees "
                         "(step - sched_from) of (--steps - sched_from). For continued "
                         "training of an already-annealed ckpt.")
    ap.add_argument("--rewarm", type=int, default=0,
                    help="with --sched_from: linear LR ramp over this many steps from the restart")
    ap.add_argument("--resume", action="store_true", help="continue from ckpt step")
    ap.add_argument("--save_every", type=int, default=250)
    ap.add_argument("--val_every", type=int, default=1000,
                    help="honest val loss every N steps (fixed batches, async cost)")
    ap.add_argument("--val_batches", type=int, default=12)
    ap.add_argument("--threads", type=int, default=None,
                    help="torch CPU threads (default: nproc-4 on CPU; 8 on CUDA for "
                         "data-side ops)")
    ap.add_argument("--device", default="cuda",
                    help="training device: cuda (default, required) or cpu")
    ap.add_argument("--cache_prefix", type=str, default=None,
                    help="explicit token-cache prefix (e.g. data/train_v3full_bpe_v3_12000); "
                         "uses PREFIX_train.npy/_val.npy frozen split when present")
    ap.add_argument("--compile", action="store_true",
                    help="torch.compile model (inductor, ~6 min warmup, then ~1.5x faster steps)")
    args = ap.parse_args()
    attn_at = tuple(sorted(int(x) for x in args.attn_at.split(",") if x.strip() != ""))
    if attn_at and max(attn_at) >= args.layers:
        raise SystemExit(f"--attn_at {attn_at} out of range for --layers {args.layers}")

    nproc = os.cpu_count() or 16
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("ERROR: --device cuda but torch has no CUDA (install cu126 build)")
    device = torch.device(args.device)
    if args.device == "cuda":
        torch.set_num_threads(args.threads or 8)
        args.bf16 = True  # Ampere+ bf16 tensor cores: free speed, no quality loss
        # NOTE: no reduced-precision flags on purpose (TF32/bf16-reduced would
        # change Muon NS numerics - v3 quality must stay exact).
        torch.backends.cudnn.benchmark = True  # fixed shapes: autotune depthwise conv
        print(f"CUDA: {torch.cuda.get_device_name(0)} "
              f"(cc {torch.cuda.get_device_capability(0)}), bf16 auto-ON")
    else:
        threads = args.threads or max(4, nproc - 4)
        torch.set_num_threads(threads)
    torch.set_num_interop_threads(min(2, max(1, torch.get_num_threads() // 6)))

    # dataset presets (explicit --mb/--min_score win over preset)
    if args.data_path:
        data_path = args.data_path
        mb = args.mb or int(os.path.getsize(data_path) / 1e6)
        score = 0
        print(f"explicit data path: {data_path} ({os.path.getsize(data_path)/1e6:.0f} MB, no collection)")
        data_base = os.path.splitext(os.path.basename(data_path))[0]
        tok_base = os.path.splitext(os.path.basename(args.tok_path))[0]
        cache = f"data/{data_base}_{tok_base}.npy"
    elif args.data == "hq":
        mb, score, path = args.mb or 80, args.min_score or 4, "data/fineweb_edu_hq.txt"
        data_path = ensure_best_dataset(path, target_mb=mb, min_score=score)
    elif args.data == "mix":
        from procai.data import ensure_mix_dataset
        mb, score = args.mb or 100, 0
        data_path = ensure_mix_dataset(target_mb=mb)
    else:
        mb, score = args.mb or 30, args.min_score or 3
        data_path = ensure_fineweb_edu(target_mb=mb, min_score=score)

    print(f"torch {torch.__version__}, device={args.device}, "
          f"cpu_threads={torch.get_num_threads()} (nproc={nproc})")
    os.makedirs("checkpoints", exist_ok=True)
    if args.make_bpe:
        from procai.bpe import ensure_bpe
        ensure_bpe(data_path, save_path=args.tok_path)
    tok = BPETokenizer.load(args.tok_path)
    if args.cache_prefix:
        cp = args.cache_prefix
        cache = cp if cp.endswith(".npy") else cp + ".npy"
    elif args.data_path:
        pass  # cache already derived from data_path above
    else:
        data_base = os.path.splitext(os.path.basename(data_path))[0]
        tok_base = os.path.splitext(os.path.basename(args.tok_path))[0]
        cache = f"data/{data_base}_{tok_base}.npy"
    prefix = cache[:-4] if cache.endswith(".npy") else cache
    val_ids = None
    val_frozen = False
    if has_split(prefix):
        ids, val_ids, manifest = load_split(prefix, mmap_train=True, vocab=tok.vocab_size)
        val_frozen = True
        print(f"frozen split: train={len(ids)} val={len(val_ids)} "
              f"(docs {manifest['docs_train']}/{manifest['docs_val']}, "
              f"built {manifest['created']})")
    elif os.path.exists(cache):
        ids = onp.load(cache)
        print(f"loaded cached ids: {cache}, tokens: {len(ids)}")
    else:
        raw = open(data_path).read()
        # chunked: a one-shot encode of 300MB+ text would eat >12 GB RAM (OOM).
        # Cuts land on doc boundaries so prefix-space BPE matches per-doc
        # encoding (legacy flat caches still are NOT comparable to frozen splits).
        CH = 4 * 1024 * 1024
        parts = []
        i = 0
        while i < len(raw):
            j = i + CH
            if j < len(raw):
                k = raw.rfind("\n\n", i, j)
                if k > i:
                    j = k + 2
            parts.append(onp.array(tok.encode(raw[i:j]), dtype=onp.int64))
            if (i // CH) % 10 == 0:
                print(f"  tokenize {i/1e6:.0f}/{len(raw)/1e6:.0f} MB", flush=True)
            i = j
        ids = onp.concatenate(parts)
        nchars = len(raw)
        del parts, raw
        onp.save(cache, ids)
        print(f"chars: {nchars}, vocab: {tok.vocab_size}, tokens: {len(ids)} (cached to {cache})")

    if args.hybrid:
        model = ProcLMv2(tok.vocab_size, d=args.d, layers=args.layers, tie=args.tie,
                         attn_at=attn_at, heads=args.heads, window=args.window,
                         ckpt_blocks=args.ckpt_blocks)
        print(f"hybrid attention at blocks {attn_at} (heads={args.heads}, window={args.window})")
    else:
        model = ProcLM(tok.vocab_size, d=args.d, layers=args.layers, tie=args.tie,
                       ckpt_blocks=args.ckpt_blocks)
    print(f"params: {model.n_params()/1e6:.1f}M")
    if args.mtp:
        model.init_mtp(args.mtp, args.mtp_style)
        print(f"MTP: {args.mtp} extra heads ({args.mtp_style}), "
              f"params: {model.n_params()/1e6:.1f}M")
    if args.loop_core and not args.hybrid:
        raise SystemExit("--loop_core needs --hybrid (the v3.1 backbone)")
    if args.loop_core and args.mtp:
        raise SystemExit("--loop_core + --mtp untested (forward_mtp is base-path only)")
    if args.loop_core:
        model.init_loop(passes=args.loop_T)
        print(f"loop: enabled (T={args.loop_T}, prelude 0-3, core 4-11, coda 12-15)")
        if args.loop_freeze:
            from procai.torch_model import freeze_for_loop
            tr, fr = freeze_for_loop(model)
            print(f"loop: frozen {fr/1e6:.1f}M, trainable {tr/1e6:.1f}M (core+adapter+U)")
    if args.loop_core and args.compile:
        print("WARN: --compile with --loop_core: the loop_stats side-channel "
              "may not update under inductor (pilot: drop --compile)")
    raw_model = model  # state_dict always via raw (compile adds _orig_mod. prefix)
    raw_model.to(device)
    dev_type = "cuda" if args.device == "cuda" else "cpu"
    if args.compile and (args.accum > 1 or args.surprise_keep < 1.0):
        print("WARN: --compile with --accum>1/surprise<1 recompiles per micro-shape; expect stalls")
    if args.compile:
        print("compiling model with inductor (takes minutes, one time)...", flush=True)
        t0c = time.time()
        # NOTE: inductor specializes on shapes -> warm up with the exact train
        # shape, under the same autocast the steps use (else it recompiles).
        # Preview/val deliberately run on raw_model (varying shapes).
        if args.device == "cuda":
            # Default inductor mode: max-autotune(-gemm) needs more SMs than a
            # 3070 Laptop has (verified warning) and cudagraphs break on
            # in-place Muon updates. Plain compile is the measured optimum.
            model = torch.compile(raw_model)
        else:
            model = torch.compile(raw_model)
        with torch.autocast(dev_type, dtype=torch.bfloat16, enabled=args.bf16):
            _d = torch.zeros(args.batch, args.seqlen - 1, dtype=torch.long, device=device)
            with torch.no_grad():
                model(_d)
        print(f"  compiled in {time.time()-t0c:.0f}s", flush=True)
    if args.optim == "muon":
        from procai.muon import Muon, split_params
        mp, ap_ = split_params(raw_model)
        print(f"muon params: {sum(p.numel() for p in mp)/1e6:.1f}M, adam params: {sum(p.numel() for p in ap_)/1e6:.1f}M")
        muon_opt = Muon(mp, lr=args.muon_lr, ns_steps=args.ns_steps,
                        ns_bf16=args.ns_bf16)
        adam_opt = make_adam(ap_, lr=args.lr)
        opts = [("muon", muon_opt, args.muon_lr), ("adam", adam_opt, args.lr)]
    elif args.optim == "lion":
        from procai.optim import Lion
        lion_opt = Lion(raw_model.parameters(), lr=args.lr / 10)
        print(f"lion lr={args.lr/10:.1e} (base/10 rule), 1 state")
        opts = [("lion", lion_opt, args.lr / 10)]
    elif args.optim == "sophia":
        from procai.optim import SophiaH
        soph_opt = SophiaH(raw_model.parameters(), lr=args.lr)
        opts = [("sophia", soph_opt, args.lr)]
    elif args.optim == "muonclip":
        from procai.optim import MuonClip
        from procai.muon import split_params as _split
        mp, ap_ = _split(raw_model)
        print(f"muonclip params: {sum(p.numel() for p in mp)/1e6:.1f}M, adam params: {sum(p.numel() for p in ap_)/1e6:.1f}M")
        muon_opt = MuonClip(mp, lr=args.muon_lr, ns_steps=args.ns_steps,
                             ns_bf16=args.ns_bf16)
        adam_opt = make_adam(ap_, lr=args.lr)
        opts = [("muonclip", muon_opt, args.muon_lr), ("adam", adam_opt, args.lr)]
    elif args.optim == "schedulefree":
        from procai.optim import ScheduleFreeAdamW
        sf_opt = ScheduleFreeAdamW(raw_model.parameters(), lr=args.lr)
        print("schedule-free: no LR schedule (WSD/cosine ignored for this opt)")
        opts = [("sf", sf_opt, args.lr)]
    elif args.optim == "shampoo":
        from procai.optim import ShampooLite
        sh_opt = ShampooLite(raw_model.parameters(), lr=args.lr)
        opts = [("shampoo", sh_opt, args.lr)]
    else:
        opts = [("adam", make_adam(raw_model.parameters(), lr=args.lr), args.lr)]
    is_schedulefree = args.optim == "schedulefree"
    N = len(ids)
    if not val_frozen and len(ids) > 512 * 1024 + args.seqlen + 1:
        N = len(ids) - 512 * 1024  # legacy tail val: keep train off the val region
    mix_ids = None
    if args.mix_prefix and args.mix_frac > 0:
        mix_ids = onp.load(args.mix_prefix + "_train.npy", mmap_mode="r")
        print(f"mix: {args.mix_frac:.0%} of rows from {args.mix_prefix} ({len(mix_ids)} tokens)")
    start = 1
    if args.resume:
        if not os.path.exists(args.ckpt):
            print(f"WARNING: --resume but {args.ckpt} missing -> training from scratch")
        else:
            ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
            want = (tok.vocab_size, args.d, args.layers,
                    {"hybrid": args.hybrid, "attn_at": attn_at, "heads": args.heads,
                     "window": args.window, "tie": args.tie})
            if cfg_key(ck.get("cfg", ())) == cfg_key(want):
                own, have = set(raw_model.state_dict()), set(ck["sd"])
                missing, unexpected = own - have, have - own
                gap = {k for k in missing if k.endswith((".Wf.bias", ".Wi.bias"))}
                loop_gap = {k for k in missing if "loop_" in k}
                gap |= loop_gap
                assert not (missing - gap) and not unexpected, \
                    f"ckpt/model mismatch: missing={sorted(missing - gap)[:5]} unexpected={sorted(unexpected)[:5]}"
                raw_model.load_state_dict(ck["sd"], strict=False)
                if gap - loop_gap:
                    print(f"note: {len(gap - loop_gap)} gate biases start fresh (forget-bias upgrade)")
                if loop_gap:
                    print(f"note: loop adapter starts fresh ({len(loop_gap)} keys, ckpt predates LoopCore-2)")
                if bool(ck.get("loop", False)) != bool(args.loop_core):
                    print(f"note: ckpt loop={bool(ck.get('loop', False))} but this run loop={bool(args.loop_core)}")
                if isinstance(ck.get("sched"), dict):
                    for k, v in (("steps", args.steps), ("schedule", args.schedule),
                                 ("decay_frac", args.decay_frac), ("warmup", args.warmup),
                                 ("lr", args.lr), ("muon_lr", args.muon_lr),
                                 ("tok", args.tok_path), ("vocab", tok.vocab_size)):
                        if ck["sched"].get(k) != v:
                            print(f"note: ckpt {k}={ck['sched'].get(k)} != run {k}={v}")
                if args.fresh_opt:
                    print("fresh optimizer (requested, weights+step kept)")
                elif ck.get("optim") not in (None, args.optim):
                    print(f"ckpt optim={ck['optim']} != --optim {args.optim}, fresh optimizer")
                else:
                    # load each part on its OWN try: a corrupt adam state must
                    # not throw away good muon/muonclip momentum (and vice
                    # versa), and an unusable state falls back to fresh for
                    # that part instead of poisoning training with nan
                    loaded, skipped = [], []
                    parts = [("opt", opts[-1][1]),
                             ("muon", opts[0][1] if len(opts) > 1 else None)]
                    for key, o in parts:
                        st = ck.get(key)
                        if o is None or not isinstance(st, dict):
                            continue
                        probs = opt_state_problems(st)
                        if probs:
                            skipped.append(key)
                            print(f"WARN: ckpt {key} optimizer state unusable "
                                  f"({'; '.join(probs)}) -> fresh {key}")
                            continue
                        try:
                            o.load_state_dict(st)
                            loaded.append(key)
                        except Exception as e:
                            skipped.append(key)
                            print(f"{key} state incompatible ({e}), fresh {key}")
                    if loaded:
                        for _, o, _ in opts:  # opt states (momentum/variance) to device
                            for s in o.state.values():
                                for t in s.values() if isinstance(s, dict) else [s]:
                                    if torch.is_tensor(t):
                                        t.data = t.data.to(device)
                        print(f"loaded optimizer state ({'+'.join(loaded)})"
                              + (f", fresh: {','.join(skipped)}" if skipped else ""))
                    else:
                        print("no compatible opt state, fresh optimizer")
                start = int(ck.get("step", 0)) + 1
                print(f"resumed from step {start-1}")
            elif args.hybrid and cfg_key(ck.get("cfg", ()))[:3] == (tok.vocab_size, args.d, args.layers):
                from procai.torch_model import surgery_v1_to_v2
                print("pure ckpt + --hybrid: surgery (shared weights kept, attn fresh)")
                new_ck = surgery_v1_to_v2(args.ckpt, attn_at=attn_at, heads=args.heads,
                                          window=args.window, tie=args.tie)
                raw_model.load_state_dict(new_ck["sd"])
                print("fresh optimizer (surgery: no opt carry-over)")
                start = int(new_ck.get("step", 0)) + 1
                print(f"resumed from step {start-1}")
            else:
                raise SystemExit(f"ckpt config mismatch, refusing to overwrite {args.ckpt} "
                                 f"(check --d/--layers/--tie/--hybrid/--tok_path)")

    # seed from start step: a resume continues with fresh batches instead of
    # replaying the step 1..N sequence (old default_rng(0) did exactly that)
    rng = onp.random.default_rng(start)
    torch.manual_seed(start)
    print(f"train batches rng seed={start} (N={N} tokens)")

    import threading
    _save_thread = [None]

    def save(step):
        cfg = (tok.vocab_size, args.d, args.layers,
               {"hybrid": args.hybrid, "attn_at": attn_at, "heads": args.heads,
                "window": args.window, "tie": args.tie})
        # D2H snapshot MUST be synchronous: with non_blocking=True the CPU
        # read below races the DMA and tears the copy (measured: 30/30 torn on
        # a 30MB tensor, worst case a whole buffer of stale foreign bytes).
        # Torn optimizer state = negative exp_avg_sq / garbage step -> resume
        # nan; torn weights = silent corruption. Sync copies cost ~ms per save.
        def _cpu_copy(obj):
            if torch.is_tensor(obj):
                # .clone(): on CUDA .to("cpu") already copies, but on CPU it is
                # a no-op alias - without clone the async writer would race training.
                return obj.detach().to("cpu").clone()
            if isinstance(obj, dict):
                return {k: _cpu_copy(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_cpu_copy(v) for v in obj]
            return obj

        def _snapshot(build):
            """Build an optimizer-state snapshot and refuse to persist a bad
            one: retry once (tears are transient), else save None so resume
            starts that part fresh WITH a loud message instead of loading nan."""
            st = build()
            if not opt_state_problems(st):
                return st
            st = build()
            probs = opt_state_problems(st)
            if probs:
                print(f"WARN: step {step}: corrupt optimizer snapshot "
                      f"({'; '.join(probs)}) - saving None (resume -> fresh)")
                return None
            return st

        payload = {"sd": {k: v.detach().to("cpu").clone()  # clone: CPU .to() aliases,
                          for k, v in raw_model.state_dict().items()},  # async writer would race training
                   "opt": _snapshot(lambda: _cpu_copy(opts[-1][1].state_dict())),
                   # second optimizer of a split setup (muon / muonclip);
                   # None for single-optimizer runs
                   "muon": _snapshot(lambda: _cpu_copy(opts[0][1].state_dict()))
                           if len(opts) > 1 else None,
                   "optim": args.optim,
                   "loop": bool(args.loop_core),
                   "sched": {"steps": args.steps, "schedule": args.schedule,
                             "decay_frac": args.decay_frac, "warmup": args.warmup,
                             "lr": args.lr, "muon_lr": args.muon_lr,
                             "tok": args.tok_path, "vocab": tok.vocab_size},
                   "cfg": cfg, "step": step}
        bad_w = [k for k, v in payload["sd"].items()
                 if torch.is_tensor(v) and not torch.isfinite(v.float()).all()]
        if bad_w:
            print(f"WARN: step {step}: non-finite weights in snapshot: {bad_w[:5]} - "
                  f"NOT overwriting {args.ckpt} (writing {args.ckpt}.corrupt instead)")
            torch.save(payload, args.ckpt + ".corrupt")
            return
        prev = _save_thread[0]
        if prev is not None:
            prev.join()  # never overlap two writers; tmp+replace keeps ckpt valid
        if args.device == "cuda":
            torch.cuda.synchronize()
        tmp = args.ckpt + ".tmp"

        def _write():
            torch.save(payload, tmp)
            with open(tmp, "rb") as f:
                os.fsync(f.fileno())  # crash-safe: no torn ckpt on power loss
            os.replace(tmp, args.ckpt)

        _save_thread[0] = threading.Thread(target=_write, daemon=True)
        _save_thread[0].start()

    s0 = args.sched_from or 0

    def set_lrs(step):
        ramp = (min(1.0, max(0, step - s0) / max(1, args.rewarm)) if args.rewarm
                else min(1.0, max(0, step) / max(1, args.warmup)))
        f = 1.0 if is_schedulefree else lr_factor(step - s0, args.steps - s0,
                                                 args.schedule, args.decay_frac)
        for _, o, base in opts:
            for pg in o.param_groups:
                pg["lr"] = base * f * ramp

    def zero_grads():
        for _, o, _ in opts:
            o.zero_grad(set_to_none=True)

    def prepare_opts():
        for name, o, _ in opts:
            if name == "sf":
                o.prepare()

    def finish_opts():
        for name, o, _ in opts:
            if name == "sf":
                o.finish()
            else:
                o.step()

    if args.mtp and args.surprise_keep < 1.0:
        print("note: --surprise_keep ignored under --mtp (main-head-only design)")

    def surprise_subset(mb):
        """Keep the hardest fraction of sequences (no-grad scoring forward)."""
        if args.surprise_keep >= 1.0 or mb.shape[0] < 2:
            return mb
        mb_pos = torch.where(mb >= 0, mb, -mb - 1)  # decode -(id+1) markers: never feed negatives to Embedding
        with torch.autocast(dev_type, dtype=torch.bfloat16, enabled=args.bf16):
            with torch.no_grad():
                lg = model(mb_pos[:, :-1])
                per = F.cross_entropy(
                    lg.float().reshape(-1, tok.vocab_size), mb_pos[:, 1:].reshape(-1),
                    reduction="none").view(mb.shape[0], -1).mean(1)
        k = max(1, int(mb.shape[0] * args.surprise_keep))
        keep = torch.topk(per, k, sorted=False).indices
        return mb[keep]

    def micro_loss(mb):
        """Loss for one micro-batch (no backward, no zero_grad).

        Rows from --mix_prefix may mark context-only tokens (a synthetic task's question) as -(id+1):
        they are fed to the model as ordinary ids but excluded from the loss, so the gradient comes
        from the answer instead of from predicting random operands (irreducible noise).
        Returns (loss, n_valid): the caller weights micros by valid tokens so the
        step gradient is the true per-token mean even when micros mask different amounts."""
        keep = mb >= 0
        mb = torch.where(keep, mb, -mb - 1)
        with torch.autocast(dev_type, dtype=torch.bfloat16, enabled=args.bf16):
            if args.mtp:
                outs = model.forward_mtp(mb[:, :-1], extra=args.mtp)
                loss, w, wsum = 0.0, 1.0, 0.0
                for k, lg in enumerate(outs):
                    tgt = mb[:, 1 + k:].masked_fill(~keep[:, 1 + k:], -100)
                    if args.loss_ignore_first:
                        kk = args.loss_ignore_first
                        lg, tgt = lg[:, kk:], tgt[:, kk:]
                    loss = loss + w * F.cross_entropy(
                        lg.float().reshape(-1, tok.vocab_size), tgt.reshape(-1),
                        ignore_index=-100)
                    wsum += w
                    w *= 0.5
                n_main = mb.shape[0] * max(1, mb.shape[1] - 1 - (args.loss_ignore_first or 0))
                return loss / wsum, n_main
            logits = model(mb[:, :-1])
            tgt = mb[:, 1:].masked_fill(~keep[:, 1:], -100)
            k = args.loss_ignore_first
            if k:
                logits, tgt = logits[:, k:], tgt[:, k:]
            if args.ce_chunks > 1:
                tot, n, off = 0.0, 0, 0
                for chunk in logits.split(logits.shape[1] // args.ce_chunks + 1, dim=1):
                    tc = tgt[:, off:off + chunk.shape[1]]
                    tot = tot + F.cross_entropy(
                        chunk.float().reshape(-1, tok.vocab_size), tc.reshape(-1),
                        reduction="sum", ignore_index=-100)
                    n = n + (tc != -100).sum()
                    off += chunk.shape[1]
                n = n.clamp(min=1) if torch.is_tensor(n) else max(1, n)
                return tot / n, n
            n = (tgt != -100).sum().clamp(min=1)
            return F.cross_entropy(logits.float().reshape(-1, tok.vocab_size), tgt.reshape(-1),
                                   ignore_index=-100), n

    t0 = time.time()
    print(f"precision: {'bf16-mixed (fp32 master, bf16 VAL on CUDA)' if args.bf16 else 'fp32'}")
    accum = max(1, args.accum)
    end = min(args.steps, args.stop_at) if args.stop_at else args.steps
    for step in range(start, end + 1):
        set_lrs(step)
        starts = rng.integers(0, N - args.seqlen - 1, size=args.batch)
        if mix_ids is not None:
            use_mix = rng.random(args.batch) < args.mix_frac
            mstarts = rng.integers(0, len(mix_ids) - args.seqlen - 1, size=args.batch)
            rows = [mix_ids[m:m + args.seqlen] if u else ids[s:s + args.seqlen]
                    for s, m, u in zip(starts, mstarts, use_mix)]
        else:
            rows = [ids[s:s + args.seqlen] for s in starts]
        b = torch.tensor(onp.stack(rows), dtype=torch.long)
        if args.device == "cuda":
            b = b.pin_memory().to(device, non_blocking=True)
        else:
            b = b.to(device)
        prepare_opts()  # schedule-free: evaluate at y (no-op for other opts)
        zero_grads()
        # tensor (not 0.0): stays safe even if every micro-batch got filtered out
        loss = torch.zeros((), device=device)
        micros = list(b.split((args.batch + accum - 1) // accum))
        if args.surprise_keep < 1.0 and not args.mtp:
            micros = [m for m in (surprise_subset(mb) for mb in micros) if m.shape[0] > 0]
        # backward per micro (not one at the end): each graph frees before the
        # next is built, so peak = 1 micro-batch. Weighted by valid tokens so
        # the step gradient is the true per-token mean even when micros mask
        # different amounts (answer-only rows, ignored prefix, surprise).
        tot_n = 0
        for mb in micros:
            l, n = micro_loss(mb)
            n_int = int(n) if not torch.is_tensor(n) else int(n.item())
            tot_n += n_int
            (l * n_int).backward()
            loss = loss + (l.detach() * n_int)
        tot_n = max(1, tot_n)
        loss = loss / tot_n
        for p in raw_model.parameters():
            if p.grad is not None:
                p.grad.div_(tot_n)
        gnorm = 0.0
        for _, o, _ in opts:  # clip per optimizer: Muon grads are scale-invariant,
            op = [p for g in o.param_groups for p in g["params"] if p.grad is not None]
            if op:  # joint clipping would only mis-scale the Adam side
                gnorm = max(gnorm, float(torch.nn.utils.clip_grad_norm_(op, 1.0)))
        finish_opts()
        if step % 10 == 0 or step == 1:
            lrs = "/".join(f"{o.param_groups[0]['lr']:.1e}" for _, o, _ in opts)
            print(f"step {step}/{args.steps} loss={loss.item():.3f} gnorm={float(gnorm):.2f} lr={lrs} ({time.time()-t0:.0f}s)", flush=True)
        if args.loop_core and args.loop_T == 2 and step % 50 == 0:
            st = getattr(raw_model, "loop_stats", None) or {}
            if st:
                print(f"  loop g0={st['g0'].item():.3f} g1={st['g1'].item():.3f} "
                      f"|h2|/|h1|={st['h_ratio'].item():.3f}", flush=True)
        if step % args.save_every == 0:
            save(step)
            print("  saved", args.ckpt)
            tag = "(base-path sample; loop has no streaming yet) " if args.loop_core else ""
            print("  sample: " + tag + sample_preview(raw_model, tok).replace("\n", " ")[:220])
        if step % args.val_every == 0:
            if val_frozen:
                vl = val_loss(raw_model, val_ids, tok.vocab_size, batch=args.batch,
                              seqlen=args.seqlen, batches=args.val_batches,
                              ignore_first=args.loss_ignore_first)
                src = "frozen val"
            else:
                vl = val_loss(raw_model, ids, tok.vocab_size, batch=args.batch,
                              seqlen=args.seqlen, batches=args.val_batches,
                              tail=512 * 1024, ignore_first=args.loss_ignore_first)
                src = "held-out tail (LEGACY, rebuild split for comparability)"
            print(f"  VAL loss={vl:.3f} ({src}, {args.val_batches} fixed batches)", flush=True)

    if start <= end:
        save(end)
    else:
        # --resume from a ckpt already at/after --steps: the loop did not run,
        # so there is nothing new to persist. Saving here would stamp
        # step=args.steps on weights from a LATER step (e.g. --steps 2000 over
        # a step-120000 ckpt) and rewind the schedule on the next resume.
        print(f"nothing to train: ckpt is at step {start - 1} >= end step {end}; "
              f"ckpt left untouched")
    if _save_thread[0] is not None:
        _save_thread[0].join()  # never exit with a write in flight
    print("done. saved" if start <= end else "done.", args.ckpt)
    print("final: " + sample_preview(raw_model, tok, n=100).replace("\n", " ")[:300])


def lr_factor(step, total, schedule="cosine", decay_frac=0.1):
    """Schedule multiplier (warmup handled separately, absolute from step 1 -
    never restarted on resume)."""
    if schedule == "wsd":
        decay_start = total * (1 - decay_frac)
        if step < decay_start:
            return 1.0
        p = min(max((step - decay_start) / max(1, total - decay_start), 0.0), 1.0)
        return 0.5 * (1 + math.cos(math.pi * p))
    return cosine_lr(step, total, 1.0)


def make_adam(params, lr):
    """Fused AdamW (3x faster opt step on CPU, bit-identical math), fallback."""
    try:
        return torch.optim.AdamW(params, lr=lr, fused=True)
    except Exception:
        return torch.optim.AdamW(params, lr=lr)


if __name__ == "__main__":
    main()
