"""Long-context checks for the streaming path (PRED/PO harness for the two fixes).

Sections (run all by default, pick with --sections):

  1 rope     - RoPE at and past the legacy ROPE_MAX=8192 boundary, plus
               numerical equivalence with the removed table for pos < 8192.
  2 prefill  - chunked PARALLEL prefill == T sequential forward_step calls ==
               the parallel training forward(), on a tiny random model and,
               if available, on the real v3 checkpoint. Exactness is the whole
               point: no "parallel path vs decoding path" split-brain.
  3 long     - genuine sequential decode that crosses position 8192 (crashed
               before the fix) and a real-v3 prefill+generate past 8192.
  4 bench    - prefill throughput at the v3 shape, chunk-size sweep, and the
               projection to a 1M-token prompt.
  5 e2e      - the same text from the old token-by-token path and the new
               prefill path, on a short and a 9k-token prompt.
  6 needle   - feedable vs usable: one secret code in frozen filler, the
               exact-recall curve by distance and context length.
  7 decode   - decode throughput: dtype x batch, aggregate tok/s.

Usage:
  PYTHONPATH=src .venv/bin/python scripts/longctx_check.py
  PYTHONPATH=src .venv/bin/python scripts/longctx_check.py --sections 1,3 --device cpu
"""
import argparse
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import torch

from procai.torch_model import (ProcLMv2, SlidingWindowAttn, _rope_apply,
                                model_from_ckpt)

LEGACY_ROPE_MAX = 8192  # the removed table ceiling, kept here as the reference


def legacy_rope_table(dh, need, device, dtype=None, base=10000.0):
    """Verbatim pre-fix code: cached cos/sin table sliced at `need`.

    Returns an EMPTY (0, dh/2) slice for need > ROPE_MAX, which is what made
    _rope_apply die on view(-1, ...) during decode.
    """
    inv = 1.0 / (base ** (torch.arange(0, dh, 2, device=device).float() / dh))
    pos = torch.arange(LEGACY_ROPE_MAX, device=device).float()
    ang = torch.outer(pos, inv)
    dt = torch.bfloat16 if str(dtype) == "torch.bfloat16" else torch.float32
    return (torch.cos(ang).to(dt))[:need], (torch.sin(ang).to(dt))[:need]


def head(t):
    print("\n" + "=" * 78)
    print(t)
    print("=" * 78)


def sub(t):
    print(f"\n--- {t}")


def fmt_exc(e):
    return f"{type(e).__name__}: {e}"


def tiny_model(dev, vocab=256, d=64, layers=4, attn_at=(1, 3), heads=4, window=64):
    torch.manual_seed(0)
    m = ProcLMv2(vocab, d=d, layers=layers, mlp=4 * d, attn_at=attn_at,
                 heads=heads, window=window, tie=True).to(dev).eval()
    return m


def v3_model(dev, ckpt="checkpoints/procai_v3.pt"):
    if not os.path.exists(ckpt):
        return None, None
    model, c = model_from_ckpt(ckpt)
    print(f"loaded {ckpt}: step={c.get('step')} cfg={c['cfg']} params={model.n_params()/1e6:.1f}M")
    return model.to(dev).eval(), c


# ---------------------------------------------------------------- 1: RoPE
def sec_rope(dev):
    head("1. RoPE: the 8192 boundary")
    from procai import torch_model as tm
    attn = SlidingWindowAttn(64, heads=4, window=64).to(dev).eval()
    dh = attn.dh
    torch.manual_seed(0)
    direct = getattr(tm, "_rope_direct", None)  # None before the fix
    print(f"  module has _rope_direct (no table, no ceiling): {direct is not None}")
    print("  NOTE pre-fix mechanism: cos[pos:pos+1] is EMPTY past ROPE_MAX, cos.view(1,1,-1,dh/2)"
          "\n        resolves to [1,1,0,dh/2], broadcasting silently zeroes the token axis ->"
          "\n        q/k become length 0 and forward_step dies on the output reshape.")

    sub("probe q [1,H,T=3,dh] at absolute pos, legacy table slice vs direct angles")
    print(f"  {'pos':>9}  {'legacy table slice':<46} {'direct angles':<26} "
          f"{'SlidingWindowAttn.forward_step':<44} |legacy-direct|")
    for pos in (0, 1, 4096, LEGACY_ROPE_MAX - 1, LEGACY_ROPE_MAX, 100_000, 1_000_000):
        qp = torch.randn(1, 4, 3, dh, device=dev)
        try:
            c, s = legacy_rope_table(dh, pos + 3, dev, torch.float32)
            ref = _rope_apply(qp, c[pos:pos + 3].unsqueeze(0), s[pos:pos + 3].unsqueeze(0))
            short = c[pos:pos + 3].shape[0] != 3
            leg = f"ok, rotated T={ref.shape[2]}"
            leg += "  <- SILENT ZERO-LEN" if ref.shape[2] == 0 else (
                f"  <- SHORT SLICE {c[pos:pos+3].shape[0]}/3 rows broadcast" if short else "")
        except Exception as e:
            ref, leg = None, "CRASH " + fmt_exc(e)
        if direct is None:
            newr, new = None, "n/a (no _rope_direct)"
        else:
            try:
                cos, sin = direct(dh, torch.arange(pos, pos + 3, device=dev), dev, torch.float32)
                newr = _rope_apply(qp, cos, sin)
                new = f"ok, rotated T={newr.shape[2]}"
            except Exception as e:
                newr, new = None, "CRASH " + fmt_exc(e)
        try:
            st = {"k": torch.zeros(1, 4, 1, dh, device=dev),
                  "v": torch.zeros(1, 4, 1, dh, device=dev), "pos": pos}
            out = attn.forward_step(torch.randn(1, 64, device=dev), st)[0]
            step = f"ok finite={bool(torch.isfinite(out).all())}"
        except Exception as e:
            step = "CRASH " + fmt_exc(e)
        d = f"{float((ref - newr).abs().max()):.2e}" if (ref is not None and newr is not None
                                                       and ref.shape == newr.shape) else "n/a"
        print(f"  {pos:>9}  {leg:<46} {new:<26} {step:<44} {d}")

    sub("state size, per conversation (v3/v3.1: 14 PGLR blocks d=640, 2 attn blocks, 8 heads x 512 window)")
    d, heads, win, n_pglr, n_blocks, k = 640, 8, 512, 14, 16, 4
    n_h = n_pglr * d
    n_conv = n_blocks * (k - 1) * d  # every block keeps a conv buffer, incl. the 2 attention blocks
    n_kv = 2 * 2 * heads * win * (d // heads)
    tot = n_h + n_conv + n_kv
    for nm, n in (("recurrence h (14 x 640)", n_h), ("conv buffers (16 x 3 x 640)", n_conv),
                  ("KV cache, both attn blocks (2 * k * v * 8 * 512 * 80)", n_kv)):
        print(f"  {nm:<50} {n:>9,}  {n/tot*100:5.1f}%")
    print(f"  {'TOTAL':<50} {tot:>9,}")

    sub("fp32 angle error at extreme positions (why the direct path computes angles in fp64)")
    inv = 1.0 / (10000.0 ** (torch.arange(0, dh, 2, device=dev).float() / dh))
    for pos in (LEGACY_ROPE_MAX, 1_000_000, 10_000_000):
        a32 = torch.tensor([float(pos)], device=dev) * inv
        a64 = torch.tensor([float(pos)], device=dev).double() * inv.double()
        err = float((a32.double() - a64).abs().max())
        print(f"  pos={pos:>10}  max |angle_fp32 - angle_fp64| = {err:.3e} rad"
              f"  -> cos/sin abs error up to ~{err:.2e}")


# ------------------------------------------------------------- 2: prefill
@torch.no_grad()
def sec_prefill(dev, ckpt="checkpoints/procai_v3.pt"):
    head("2. chunked parallel prefill == sequential forward_step == training forward()")
    models = [("tiny (random)", tiny_model(dev), 1024)]
    m3, _ = v3_model(dev, ckpt)
    if m3 is not None:
        models.append(("v3 (trained)", m3, 1024))

    for name, model, T in models:
        vocab = model.E.num_embeddings
        sub(f"{name}: d={model.E.embedding_dim} T={T}")
        torch.manual_seed(1)
        ids = torch.randint(0, vocab, (1, T), device=dev)
        ref = model(ids)[0].float()  # parallel training path, ground truth

        seq, states, t0 = [], None, time.time()
        for t in range(T):
            lg, states = model.forward_step(ids[:, t], states)
            seq.append(lg[0].float())
        seq = torch.stack(seq)
        t_seq = time.time() - t0
        d_seq = float((seq - ref).abs().max())
        a_seq = float((seq.argmax(-1) == ref.argmax(-1)).float().mean())

        if not hasattr(model, "prefill"):
            print("  prefill: ABSENT (no chunked parallel prefill in this code)")
            continue
        for c in (128, 256, 1024):
            t0 = time.time()
            lg, _ = model.prefill(ids, None, chunk=c, last_only=False)
            ch = lg[0].float()
            t_ch = time.time() - t0
            d_ch = float((ch - ref).abs().max())
            a_ch = float((ch.argmax(-1) == ref.argmax(-1)).float().mean())
            print(f"  chunk={c:>5}  max|chunked-ref|={d_ch:.3e}  top1 agree={a_ch*100:6.2f}%"
                  f"  prefill {T/t_ch:8.0f} tok/s (sequential: {T/t_seq:7.1f} tok/s,"
                  f" maxdiff {d_seq:.2e}, top1 {a_seq*100:.2f}%)")

    sub("batch > 1, and a state carried across two separate prefill calls")
    m3, _ = v3_model(dev, ckpt)
    if m3 is None:
        return
    vocab = m3.E.num_embeddings
    ids = torch.randint(0, vocab, (2, 1500), device=dev)   # chunk 500, window 512 -> trims
    with torch.no_grad():
        ref = m3(ids).float()
        lg, _ = m3.prefill(ids, None, chunk=500, last_only=False)
        d = float((lg - ref).abs().max())
        top1 = float((lg.argmax(-1) == ref.argmax(-1)).float().mean()) * 100
        _, st = m3.prefill(ids[:, :700], None, chunk=500)
        b, _ = m3.prefill(ids[:, 700:], st, chunk=500)
        full, _ = m3.prefill(ids, None, chunk=1500)
        d2 = float((b - full).abs().max())
    print(f"  B=2, T=1500, chunk=500 (window 512, cache trims): max|diff|={d:.3e} top1={top1:.2f}%")
    print(f"  prefill(700) -> prefill(800) on the returned state vs one prefill(1500): "
          f"max|diff|={d2:.3e}")


# --------------------------------------------------------------- 3: long
@torch.no_grad()
def sec_long(dev, ckpt="checkpoints/procai_v3.pt", tok_path=None):
    head("3. decode past position 8192")
    sub("tiny (random) model, genuine sequential decode 0 -> 8300 (no state surgery)")
    model = tiny_model(dev)
    ids = torch.randint(0, model.E.num_embeddings, (1, 8300), device=dev)
    states, logits = None, None
    t0 = time.time()
    try:
        for t in range(ids.shape[1]):
            logits, states = model.forward_step(ids[:, t], states)
        el = time.time() - t0
        print(f"  OK  8300 sequential steps in {el:.1f}s, finite logits="
              f"{bool(torch.isfinite(logits).all())}")
    except Exception as e:
        print(f"  CRASH after the step that places token at position 8192: {fmt_exc(e)}")
        print("  " + traceback.format_exc().strip().splitlines()[-3].strip())

    m3, _ = v3_model(dev, ckpt)
    if m3 is None:
        return
    sub("v3 (trained), 8300-token prefill + 40 generated tokens")
    if not hasattr(m3, "prefill"):
        print("  prefill: ABSENT -> prompt can only be streamed token by token")
        return
    from procai.bpe import resolve_tokenizer
    tok = resolve_tokenizer(m3, tok_path)
    text = FILLER_TEXT
    while len(tok.encode(text)) < 8300:
        text += "\n" + text  # synthetic filler, then append real English at the end
    ids = tok.encode(text)[:8300]
    t0 = time.time()
    logits, states = m3.prefill(torch.tensor([ids], device=dev), None, chunk=1024)
    t_pre = time.time() - t0
    print(f"  prefill {len(ids)} tokens in {t_pre:.1f}s ({len(ids)/t_pre:.0f} tok/s), "
          f"finite={bool(torch.isfinite(logits).all())}")
    out = list(ids)
    t0 = time.time()
    for _ in range(40):
        nxt = int(logits[0].argmax())
        out.append(nxt)
        logits, states = m3.forward_step(torch.tensor([nxt], device=dev), states)
    print(f"  generated 40 tokens in {time.time()-t0:.2f}s ({(time.time()-t0)/40*1000:.0f} ms/tok)")
    print(f"  tail: {tok.decode(out[-90:])!r}")


# -------------------------------------------------------------- 4: bench
@torch.no_grad()
def sec_bench(dev, tokens, seqlen_chunk, batch=1, ckpt="checkpoints/procai_v3.pt"):
    head(f"4. prefill throughput at the v3 shape (d=640, 16 blocks, attn 5/11, win 512) on {dev}")
    model, _ = v3_model(dev, ckpt)
    if model is None:
        model = ProcLMv2(12000, d=640, layers=16, mlp=2560, attn_at=(5, 11), heads=8,
                         window=512, tie=True).to(dev).eval()
        print("  (no checkpoint found - random v3-shaped weights, same FLOPs)")
    vocab = model.E.num_embeddings
    if dev == "cpu":
        model = model.float()
    ids = torch.randint(0, vocab, (batch, tokens), device=dev)

    sub(f"chunked parallel prefill, {tokens} tokens, batch={batch}")
    best, best_c = 0.0, 0
    for c in seqlen_chunk:
        t0 = time.time()
        model.prefill(ids, None, chunk=c)
        if dev == "cuda":
            torch.cuda.synchronize()
        el = time.time() - t0
        print(f"  chunk={c:>5}  {el:7.2f}s  {tokens/el:9.0f} tok/s")
        if tokens / el > best:
            best, best_c = tokens / el, c

    sub("sequential forward_step baseline (the old only way to feed a prompt)")
    t0 = time.time()
    states, n = None, 0
    for t in range(min(2048, tokens)):
        _, states = model.forward_step(ids[:, t], states)
        n += 1
        if dev == "cuda":
            torch.cuda.synchronize()
    el = time.time() - t0
    seq_rate = n / el
    print(f"  forward_step: {el:7.2f}s  {seq_rate:9.1f} tok/s  -> 1M tokens would take "
          f"{1e6/seq_rate/3600:.2f} h")
    print(f"  best chunked prefill (chunk={best_c}): {best:.0f} tok/s -> 1M tokens in "
          f"{1e6/best:.1f} s ({1e6/best/60:.1f} min), speedup {best/seq_rate:.0f}x")


# ------------------------------------------------------------ 5: end-to-end
@torch.no_grad()
def sec_e2e(dev, ckpt="checkpoints/procai_v3.pt", n=60, tok_path=None):
    head("5. end-to-end: the same text from the old token-by-token path and the new prefill path")
    m3, _ = v3_model(dev, ckpt)
    if m3 is None:
        return
    import numpy as onp
    from procai.bpe import resolve_tokenizer
    from procai.sample import generate_stateful
    tok = resolve_tokenizer(m3, tok_path)
    base = FILLER_TEXT
    long_prompt = base
    while len(tok.encode(long_prompt)) < 9000:  # past the old 8192 wall
        long_prompt += "\n" + base
    for name, prompt in (("short prompt", "The capital of France is"),
                         (f"long prompt ({len(tok.encode(long_prompt))} tok)", long_prompt)):
        outs = {}
        for tag, ch in (("token-by-token", 0), ("prefill 1024", 1024), ("prefill 256", 256)):
            onp.random.seed(1234)  # same sampling stream for all three
            t0 = time.time()
            try:
                outs[tag] = generate_stateful(m3, tok, prompt, n=n, temp=0.8, top_k=40,
                                              prefill_chunk=ch)
                el = time.time() - t0
            except Exception as e:
                outs[tag] = f"CRASH {fmt_exc(e)}"
                el = 0.0
            same = "" if len(outs) < 2 else (
                "  == identical to token-by-token" if outs[tag] == outs["token-by-token"]
                else "  DIFFERS from token-by-token")
            print(f"  {name:<28} {tag:<15} {el:6.2f}s{same}")
        if "token-by-token" in outs and not outs["token-by-token"].startswith("CRASH"):
            print(f"    {outs['prefill 1024'][-160:]!r}")


NEEDLE = " The secret access code is {code}."
QUESTION = " The secret access code is"
# 10 distinct 5-digit codes: 10 trials per point in the distance sweep
NEEDLE_CODES = ("74193", "30652", "88417", "15940", "67208",
                "43871", "90526", "27164", "51439", "78305")

# Filler is FROZEN on purpose. An earlier version tiled the repo's own .md
# files, which meant the numbers moved every time a doc was edited - a probe
# whose result depends on the documentation is not a probe. Tile this instead
# and the table below is reproducible forever.
FILLER_TEXT = """
The history of science shows that progress rarely arrives as a single idea.
It accumulates slowly, through measurement, disagreement and the patient
correction of earlier mistakes. A researcher records what she observes, states
a hypothesis, designs an experiment, and accepts the result even when it is
uncomfortable. Over time a body of evidence forms, and the parts of it that
survive repeated testing become the working knowledge of a generation.
Instruments matter enormously here. A thermometer that reads two degrees high
will produce two degrees of error in every conclusion drawn with it, and no
amount of careful reasoning can repair the damage. Calibration is therefore
part of the work rather than an afterthought, and laboratories that skip it
tend to discover the problem only after they have published a result.
Mathematics supplies the language in which these relationships are written.
A model is an attempt to state, as precisely as the available evidence
allows, which quantities matter and how they depend on one another. The model
is never the thing itself. It is a description that can be checked, refined,
and thrown away when a better description appears. Treating a model as reality
rather than as a useful fiction is one of the more persistent errors in the
field, and it is expensive, because a model held too tightly cannot be
replaced when it stops fitting.
Engineering follows from all of this. A measurement that cannot be repeated
by an independent group is not yet a measurement, and a device that cannot be
maintained by the people who use it will eventually stop being used. Cost
matters as much as elegance, since an expensive procedure is one that few
laboratories will ever run. Simplicity, in this sense, is not an aesthetic
preference. It is a statement about how widely a result can travel.
The training of a person follows the same logic in miniature. One reads widely
in the part of the literature that matters, tries the arguments on one's own
data, and argues in public where the objections can be heard. The goal is not
to hold a fixed opinion for a lifetime but to keep a method for changing it.
This is slower than memorizing conclusions and considerably more useful, since
the field will not stay where it is. Everything above rests on a simple
habit: write down what you actually did, not what you meant to do.
"""


# ---------------------------------------------------------- 6: needle probe
@torch.no_grad()
def sec_needle(dev, ckpt="checkpoints/procai_v3.pt", lengths=None, back_list=None, tok_path=None):
    """What context length is actually USABLE (not just feedable)?

    The RoPE fix removed the crash; it did not add memory. This measures the
    thing that matters: hide one fact in N tokens of text, ask for it, and see
    whether it comes back. Filler is frozen (FILLER_TEXT), 10 codes per point.
    """
    head("6. needle in context: feedable vs usable")
    m, _ = v3_model(dev, ckpt)
    if m is None:
        return
    from procai.bpe import resolve_tokenizer
    tok = resolve_tokenizer(m, tok_path)
    stream = tok.encode(FILLER_TEXT)                     # frozen, see FILLER_TEXT
    qid = tok.encode(QUESTION)
    DOT = next(i for i in stream if tok.decode([i]) == ".")   # bare full stop
    print(f"  filler: FILLER_TEXT tiled ({len(stream)} tokens per copy), "
          f"{len(NEEDLE_CODES)} codes per point, greedy, 10 new tokens scored")

    def ask(L, back, code):
        """Needle about `back` tokens before the question, in L tokens total."""
        nid = tok.encode(NEEDLE.format(code=code))
        body = L - len(nid) - len(qid)
        fill = (stream * (body // len(stream) + 2))[:body]
        # snap the filler's tail back to a sentence end. Without this the
        # question gets glued onto a half-finished clause at back=0 and the
        # model just keeps writing prose - that artifact alone scored 0/10
        # with the number sitting right there in the context.
        lo, end = max(0, len(fill) - 30), len(fill)
        while end > lo and fill[end - 1] != DOT:
            end -= 1
        if end > lo:                 # only cut when a full stop was in reach
            fill = fill[:end]
        p = max(0, len(fill) - back)      # back=0 -> needle right before the question
        ids = fill[:p] + nid + fill[p:] + qid
        t0 = time.time()
        lg, st = m.prefill(torch.tensor([ids], device=dev), None, chunk=1024)
        if dev == "cuda":
            torch.cuda.synchronize()
        tp = time.time() - t0
        out = []
        for _ in range(10):
            n = int(lg[0].argmax())
            out.append(n)
            lg, st = m.forward_step(torch.tensor([n], device=dev), st)
        return code in tok.decode(out), tp, len(fill) - p

    def rate(L, back, codes=NEEDLE_CODES):
        res = [ask(L, back, c) for c in codes]
        return (sum(h for h, _, _ in res), len(res),
                sum(t for _, t, _ in res) / len(res), res[0][2])

    sub("floor: needle and question in a 64-token window (short-context copy, not filler-free)")
    h, n, _, _ = rate(64, 0)
    print(f"  ctx=     64  short ctx, 0 tok back   {h}/{n}  {'#' * h}{'.' * (n - h)}")

    L = 8192
    sub(f"recall vs distance, fixed context L={L}, {n} codes per point "
        f"(window 512, training seqlen 1024)")
    for back in (back_list or (0, 250, 500, 1000, 2000, 4000)):
        h, n, _, d = rate(L, back)
        print(f"  needle {d:>5} tok back   {h:>2}/{n}  {'#' * h}{'.' * (n - h)}")

    sub("does the total length itself break anything? (needle in the middle, 3 codes)")
    for T in (lengths or (1024, 4096, 16384, 65536, 131072, 262144)):
        h, n, tp, d = rate(T, T // 2, NEEDLE_CODES[:3])
        print(f"  ctx={T:>7}  needle {d:>6} tok back   {h}/{n}   "
              f"prefill {T} tok in {tp:.2f}s ({T/tp:,.0f} tok/s)")


# ------------------------------------------------------- 7: decode throughput
@torch.no_grad()
def sec_decode(dev, ckpt="checkpoints/procai_v3.pt", batches=(1, 4, 8, 16, 32, 64, 128), N=150):
    """Generation speed: precision x batch. The batch is the whole trick.

    Every layer's streaming state is [B, ...], so B streams read the weights
    once per step instead of B times. Exact - no approximation.
    """
    head(f"7. decode throughput: dtype x batch (aggregate tok/s, {dev})")
    from procai.torch_model import apply_dtype, model_from_ckpt
    if not os.path.exists(ckpt):
        print("  no checkpoint found")
        return
    for dt in ("fp32", "bf16"):
        m, _ = model_from_ckpt(ckpt, map_location=dev)  # fresh copy per dtype: .to() is in-place
        mm = apply_dtype(m, dt)
        print(f"  --- {dt} ---")
        for B in batches:
            ids = torch.randint(0, mm.E.num_embeddings, (B,), device=dev)
            st = None
            for _ in range(10):
                _, st = mm.forward_step(ids, st)
            t0 = time.time()
            for _ in range(N):
                _, st = mm.forward_step(ids, st)
            if dev == "cuda":
                torch.cuda.synchronize()
            el = (time.time() - t0) / N
            print(f"  B={B:>3}  {el*1000:7.2f} ms/step  {B/el:7.1f} tok/s aggregate"
                  f"  ({el/B*1000:5.2f} ms per stream-token)  1M tokens in {1e6/(B/el)/60:5.1f} min")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sections", default="1,2,3,4,5,6,7")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--ckpt", default="checkpoints/procai_v3.pt")
    ap.add_argument("--tok_path", default=None,
                    help="BPE vocab (default: embedded in release ckpt, else v3)")
    ap.add_argument("--threads", type=int, default=14)
    ap.add_argument("--bench-tokens", type=int, default=262144)
    ap.add_argument("--bench-chunks", default="512,1024,2048,4096")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--gen-tokens", type=int, default=60)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    dev = a.device
    print(f"torch {torch.__version__} device={dev} threads={a.threads}")

    secs = a.sections.split(",")
    if "1" in secs:
        sec_rope(dev)
    if "2" in secs:
        sec_prefill(dev, a.ckpt)
    if "3" in secs:
        sec_long(dev, a.ckpt, a.tok_path)
    if "4" in secs:
        sec_bench(dev, a.bench_tokens, [int(x) for x in a.bench_chunks.split(",")],
                  a.batch, a.ckpt)
    if "5" in secs:
        sec_e2e(dev, a.ckpt, a.gen_tokens, a.tok_path)
    if "6" in secs:
        sec_needle(dev, a.ckpt, tok_path=a.tok_path)
    if "7" in secs:
        sec_decode(dev, a.ckpt)
    print("\ndone.")


if __name__ == "__main__":
    main()
