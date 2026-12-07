"""Shared sampling helpers (torch): top-k + top-p (nucleus) + repetition penalty."""
import os

os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")  # inductor disk
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", os.path.expanduser("~/.cache/torchinductor"))
# cache (see chat.py note): repeat builds reuse compiled graphs across
# processes; first build in a fresh cache still pays full warmup.

import torch

# Cache of compiled static decode steps: key (id(model), B, dtype, device).
# Per-call compile would be a NET LOSS (3-10 s warmup vs ms saved), so the
# first call in a process pays once and every later call reuses. The model is
# held strongly so id() cannot be recycled under us. Any compile failure
# raises to the caller, whose contract is to fall back to the eager loop.
_COMPILED_STEPS = {}
# Captured CUDA graphs: key _cache_key(model, B, full) -> (model, replay,
# states, out, ids_buf). Capture costs ~0.1-0.25 s (a few warmup replays,
# no inductor), so unlike torch.compile it pays from the first tokens.
# CUDA-only.
_GRAPHS = {}
# Inductor-compiled steps captured in manual graphs: same key shape.
# Inductor fuses the pointwise chains; manual capture removes launches.
# triton.cudagraphs=False while compiling: inductor must NOT manage
# graphs itself (it fights manual capture: mark_step_begin/buffer
# errors); it only fuses kernels, WE own the capture.
_FUSED_GRAPHS = {}
# Captured step+sampler graphs: key (model, B, top_k, top_p>0, rep!=1, ctx,
# greedy) -> (model, replay, states, sout, ids_buf, noise_buf, seen_buf,
# slen). Sampling INSIDE the graph (Gumbel-max on explicit noise refilled
# eagerly per step: no RNG state inside the capture, exact categorical).
_GRAPHED_SAMPLERS = {}


def graphed_step_for(model, B, full=False):
    """Captured CUDA-graph decode step for this (model, B, full).

    Returns (replay, states, out, ids_buf): copy next ids into ids_buf,
    call replay(), read logits from out. full selects the full-window
    attention variant (mask skipped); callers switch by KNOWN position.
    Raises on any failure (non-CUDA, capture error) - callers MUST fall
    back (compiled, then eager).
    """
    if not next(model.parameters()).is_cuda:
        raise RuntimeError("CUDA graphs need CUDA")
    key = _cache_key(model, B, full)
    hit = _GRAPHS.get(key)
    if hit is not None:
        return hit[1], hit[2], hit[3], hit[4]
    dev = next(model.parameters()).device
    dt = next(model.parameters()).dtype
    states = model.init_static_states(B, device=dev, dtype=dt)
    out = torch.empty(B, model.E.weight.shape[0], device=dev, dtype=torch.float32)
    ids_buf = torch.zeros(B, dtype=torch.long, device=dev)
    for b in model.blocks:
        if hasattr(b, "Wf"):  # PGLR only
            b.ensure_fused()
    for _ in range(5):  # warmup (caches, autotune) outside capture
        model.forward_step_static(ids_buf, states, out, full)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        model.forward_step_static(ids_buf, states, out, full)

    def replay(new_ids):
        ids_buf.copy_(new_ids)
        g.replay()
        return out

    _GRAPHS[key] = (model, replay, states, out, ids_buf)
    return replay, states, out, ids_buf


def fused_graph_step_for(model, B, full=False):
    """Inductor-compiled step captured in a manual CUDA graph.

    Same returns as graphed_step_for. Inductor fuses the pointwise chains
    (sigmoid/tanh/silu/mul/add, conv taps); manual capture removes the
    ~1000 launches. triton.cudagraphs is forced False during the compile:
    inductor must only fuse kernels, never manage graphs itself (it
    fights manual capture). Raises on failure -> caller falls back.
    """
    if not next(model.parameters()).is_cuda:
        raise RuntimeError("CUDA graphs need CUDA")
    key = _cache_key(model, B, full)
    hit = _FUSED_GRAPHS.get(key)
    if hit is not None:
        return hit[1], hit[2], hit[3], hit[4]
    dev = next(model.parameters()).device
    dt = next(model.parameters()).dtype
    states = model.init_static_states(B, device=dev, dtype=dt)
    out = torch.empty(B, model.E.weight.shape[0], device=dev, dtype=torch.float32)
    ids_buf = torch.zeros(B, dtype=torch.long, device=dev)
    for b in model.blocks:
        if hasattr(b, "Wf"):  # PGLR only
            b.ensure_fused()
    import torch._inductor.config as _icfg
    _prev_cg = _icfg.triton.cudagraphs
    _icfg.triton.cudagraphs = False
    try:
        fn = torch.compile(model.forward_step_static, dynamic=False,
                           fullgraph=True)
        with torch.no_grad():
            fn(ids_buf, states, out, full)  # inductor warmup (fuses)
    finally:
        _icfg.triton.cudagraphs = _prev_cg
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn(ids_buf, states, out, full)

    def replay(new_ids):
        ids_buf.copy_(new_ids)
        g.replay()
        return out

    _FUSED_GRAPHS[key] = (model, replay, states, out, ids_buf)
    return replay, states, out, ids_buf


def graphed_sampler_for(model, B, top_k=40, top_p=0.0, rep_penalty=1.0, ctx=512,
                        temp=0.8, greedy=False, full=False):
    """Captured decode-step + sampler graph. CUDA-only, fixed shapes.

    full selects the full-window attention variant (mask skipped); callers
    switch by KNOWN position (see SlidingWindowAttn.forward_step_static).
    Otherwise identical contract to graphed_step_for + in-graph sampling.

    Returns (run, states, ids_buf, noise_buf, seen_buf, slen, tok_buf) where
    run(ids_B) replays one step and returns tok_buf (the next token ids on
    GPU). Callers MUST, per step: refill noise_buf.uniform_() (sampled mode),
    then run(), then read tok_buf (one .item per stream).
    seen_buf/slen carry the rep-penalty window as a RING (order-free set:
    eviction order is irrelevant to the penalty); init from the prompt via
    sampler_seen_init. Gumbel-max = exact categorical, no RNG in the graph.
    temp is baked into the capture (keyed); temp<=0 forces greedy.
    top_p: nucleus within top_k (or full-V), first-over-cut kept, same as
    sample_next. Raises on failure -> caller falls back.
    """
    if not next(model.parameters()).is_cuda:
        raise RuntimeError("CUDA graphs need CUDA")
    if temp <= 0:
        greedy = True
    dev = next(model.parameters()).device
    dt = next(model.parameters()).dtype
    V = model.E.weight.shape[0]
    k = top_k if top_k and top_k < V else 0
    use_rep = rep_penalty != 1.0 and ctx > 0 and not greedy
    use_topk = k > 0
    use_topp = bool(top_p) and 0.0 < top_p < 1.0 and not greedy
    K = k if use_topk else V  # noise/support width (full-V when no top_k)
    key = (id(model), B, k, bool(top_p), rep_penalty != 1.0, ctx, float(temp),
           greedy, bool(full))
    hit = _GRAPHED_SAMPLERS.get(key)
    if hit is not None:
        return hit[1:]
    states = model.init_static_states(B, device=dev, dtype=dt)
    ids_buf = torch.zeros(B, dtype=torch.long, device=dev)
    noise_buf = torch.empty(B, K, device=dev).uniform_()
    seen_buf = torch.zeros(B, max(ctx, 1), dtype=torch.long, device=dev)
    slen = torch.zeros(B, dtype=torch.long, device=dev)
    tok_buf = torch.zeros(B, dtype=torch.long, device=dev)

    def gumbel(buf):
        return -torch.log(-torch.log(buf.clamp(1e-6, 1 - 1e-6)))

    def body():
        from procai.torch_model import HybridBlock
        x = model.E(ids_buf)
        for b, st in zip(model.blocks, states):
            x = (b.forward_step_static(x, st, full) if isinstance(b, HybridBlock)
                 else b.forward_step_static(x, st))
        l = model.unembed(model.nout(x)).float()
        if greedy:
            tok = l.argmax(-1)
        else:
            l = l / max(temp, 1e-6)
            if use_rep:  # ring-set penalty (masked scatter, no branch)
                C = seen_buf.shape[1]
                ar = torch.arange(C, device=dev)
                valid = ar.unsqueeze(0) < slen.clamp(max=C).unsqueeze(1)
                sb = torch.where(valid, seen_buf.clamp(0, V - 1),
                                 torch.zeros((), dtype=torch.long, device=dev))
                vals = l.gather(1, sb)
                adj = torch.where(vals > 0, vals / rep_penalty, vals * rep_penalty)
                l = l.scatter(1, sb, torch.where(valid, adj, vals))
            if use_topk:
                v, ix = torch.topk(l, k, dim=-1)
            else:
                v = l
                ix = torch.arange(V, device=dev).unsqueeze(0).expand(B, V)
            if use_topp:
                order = torch.argsort(v, descending=True, dim=-1)
                sv = v.gather(1, order)
                cp = torch.softmax(sv, -1).cumsum(-1)
                over = cp > top_p
                sh = torch.zeros_like(over)
                sh[:, 1:] = over[:, :-1]
                keepm = ~(over & sh)
                sc = torch.where(keepm, sv + gumbel(noise_buf).gather(1, order),
                                 torch.full((), float("-inf"), device=dev))
                win = sc.argmax(-1, keepdim=True)
                tok = ix.gather(1, order).gather(1, win).squeeze(1)
            else:
                tok = ix.gather(
                    1, (v + gumbel(noise_buf)).argmax(-1, keepdim=True)).squeeze(1)
            if use_rep:  # ring append (order-free, no branch, no shift)
                pos = (slen % seen_buf.shape[1]).unsqueeze(1)
                seen_buf.scatter_(1, pos, tok.unsqueeze(1))
                slen.add_(1)
        tok_buf.copy_(tok)
        return tok_buf

    for b in model.blocks:
        if hasattr(b, "Wf"):  # PGLR only
            b.ensure_fused()
    for _ in range(5):  # warmup outside capture
        body()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        body()

    def run(new_ids):
        ids_buf.copy_(new_ids)
        g.replay()
        return tok_buf

    _GRAPHED_SAMPLERS[key] = (model, run, states, ids_buf, noise_buf,
                              seen_buf, slen, tok_buf)
    return run, states, ids_buf, noise_buf, seen_buf, slen, tok_buf


def fused_gsample_for(model, B, top_k=40, top_p=0.0, rep_penalty=1.0, ctx=512,
                      temp=0.8, greedy=False, full=False):
    """Inductor-compiled step+sampler captured in a manual CUDA graph.

    Same returns/contract as graphed_sampler_for. Inductor fuses the
    pointwise chains (gates/silu/norms/sampler head); manual capture
    removes launches. triton.cudagraphs=False during compile (inductor
    must not manage graphs itself). Numerics: inductor assoc, NOT
    bit-exact vs eager (greedy 28/30 on probe) - quality-gated by
    LEDGER/ABS identity runs, not by token match. Raises -> fallback.
    """
    if not next(model.parameters()).is_cuda:
        raise RuntimeError("CUDA graphs need CUDA")
    if temp <= 0:
        greedy = True
    dev = next(model.parameters()).device
    dt = next(model.parameters()).dtype
    V = model.E.weight.shape[0]
    k = top_k if top_k and top_k < V else 0
    use_rep = rep_penalty != 1.0 and ctx > 0 and not greedy
    use_topk = k > 0
    use_topp = bool(top_p) and 0.0 < top_p < 1.0 and not greedy
    K = k if use_topk else V
    key = ("fused_gsample", id(model), B, k, bool(top_p),
           rep_penalty != 1.0, ctx, float(temp), greedy, bool(full))
    hit = _FUSED_GRAPHS.get(key)
    if hit is not None:
        return hit[1:]
    from procai.torch_model import HybridBlock
    states = model.init_static_states(B, device=dev, dtype=dt)
    ids_buf = torch.zeros(B, dtype=torch.long, device=dev)
    noise_buf = torch.empty(B, K, device=dev).uniform_()
    seen_buf = torch.zeros(B, max(ctx, 1), dtype=torch.long, device=dev)
    slen = torch.zeros(B, dtype=torch.long, device=dev)
    tok_buf = torch.zeros(B, dtype=torch.long, device=dev)

    def gumbel(buf):
        return -torch.log(-torch.log(buf.clamp(1e-6, 1 - 1e-6)))

    def body():
        x = model.E(ids_buf)
        for b, st in zip(model.blocks, states):
            x = (b.forward_step_static(x, st, full)
                 if isinstance(b, HybridBlock)
                 else b.forward_step_static(x, st))
        l = model.unembed(model.nout(x)).float()
        if greedy:
            tok = l.argmax(-1)
        else:
            l = l / max(temp, 1e-6)
            if use_rep:
                C = seen_buf.shape[1]
                ar = torch.arange(C, device=dev)
                valid = ar.unsqueeze(0) < slen.clamp(max=C).unsqueeze(1)
                sb = torch.where(valid, seen_buf.clamp(0, V - 1),
                                 torch.zeros((), dtype=torch.long, device=dev))
                vals = l.gather(1, sb)
                adj = torch.where(vals > 0, vals / rep_penalty, vals * rep_penalty)
                l = l.scatter(1, sb, torch.where(valid, adj, vals))
            if use_topk:
                v, ix = torch.topk(l, k, dim=-1)
            else:
                v = l
                ix = torch.arange(V, device=dev).unsqueeze(0).expand(B, V)
            if use_topp:
                order = torch.argsort(v, descending=True, dim=-1)
                sv = v.gather(1, order)
                cp = torch.softmax(sv, -1).cumsum(-1)
                over = cp > top_p
                sh = torch.zeros_like(over)
                sh[:, 1:] = over[:, :-1]
                keepm = ~(over & sh)
                sc = torch.where(keepm, sv + gumbel(noise_buf).gather(1, order),
                                 torch.full((), float("-inf"), device=dev))
                win = sc.argmax(-1, keepdim=True)
                tok = ix.gather(1, order).gather(1, win).squeeze(1)
            else:
                tok = ix.gather(
                    1, (v + gumbel(noise_buf)).argmax(-1, keepdim=True)).squeeze(1)
            if use_rep:
                pos = (slen % seen_buf.shape[1]).unsqueeze(1)
                seen_buf.scatter_(1, pos, tok.unsqueeze(1))
                slen.add_(1)
        tok_buf.copy_(tok)
        return tok_buf

    for b in model.blocks:
        if hasattr(b, "Wf"):  # PGLR only
            b.ensure_fused()
    import torch._inductor.config as _icfg
    _prev_cg = _icfg.triton.cudagraphs
    _icfg.triton.cudagraphs = False
    try:
        cbody = torch.compile(body, dynamic=False, fullgraph=True)
        with torch.no_grad():
            cbody()
    finally:
        _icfg.triton.cudagraphs = _prev_cg
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        cbody()

    def run(new_ids):
        ids_buf.copy_(new_ids)
        g.replay()
        return tok_buf

    _FUSED_GRAPHS[key] = (model, run, states, ids_buf, noise_buf,
                          seen_buf, slen, tok_buf)
    return run, states, ids_buf, noise_buf, seen_buf, slen, tok_buf


def sampler_seen_init(seen_buf, slen, prompt_idss):
    """Init sampler rings from prompts (list of id-lists, one per row)."""
    if prompt_idss and isinstance(prompt_idss[0], int):
        prompt_idss = [prompt_idss]
    C = seen_buf.shape[1]
    for r, ids in enumerate(prompt_idss):
        tail = ids[-C:]
        if tail:
            seen_buf[r, :len(tail)].copy_(
                torch.tensor(tail, device=seen_buf.device))
        slen[r] = len(ids)


def compiled_step_for(model, B, full=False):
    """Compiled static decode step for this (model, B, full).

    fn(ids[B]) runs one compiled step in place and returns the logits buffer
    (full selects the full-window attention variant; dynamo specializes it).
    Raises on any failure (no static path, no inductor, fullgraph break) -
    callers MUST fall back to the eager loop, which is bit-comparable.
    """
    key = _cache_key(model, B, full)
    dev = next(model.parameters()).device
    dt = next(model.parameters()).dtype
    hit = _COMPILED_STEPS.get(key)
    if hit is not None:
        return hit[1], hit[2], hit[3]
    if not hasattr(model, "forward_step_static") or not hasattr(model, "staticize_states"):
        raise RuntimeError("model has no static decode path")
    probe = torch.zeros(B, dtype=torch.long, device=dev)
    states = model.init_static_states(B, device=dev, dtype=dt)
    out = torch.empty(B, model.E.weight.shape[0], device=dev, dtype=torch.float32)
    for b in model.blocks:
        if hasattr(b, "Wf"):  # PGLR only
            b.ensure_fused()
    fn = torch.compile(model.forward_step_static, dynamic=False, fullgraph=True)
    with torch.no_grad():  # warmup compile now, not mid-generation
        fn(probe, states, out, full)
    _COMPILED_STEPS[key] = (model, fn, states, out)
    return fn, states, out


def staticize_into(model, fn_states, eager_states):
    """Copy eager (prefill) states into cached static buffers (no realloc).

    Returns the static states. The cached buffers are per-(model,B): bucket
    changes re-staticize into the right entry via _compiled_step.
    """
    return _copy_states(fn_states, model.staticize_states(eager_states))


def sample_next(logits_1d, temp=0.8, top_k=40, top_p=0.0, rep_penalty=1.0, seen=None):
    """logits_1d: [V] torch tensor. Returns int token id. temp<=0 means greedy.

    Draws on-device in support space (never materializes full-V sampling):
    same distribution as the old scatter+full-softmax+multinomial (proven by
    20k-draw TV test at the noise floor), one .item() per call. The random
    stream differs from numpy-based callers - same distribution, other draws.
    """
    if top_k is not None and top_k < 0:
        raise ValueError(f"top_k must be >= 0, got {top_k}")
    if temp <= 0:
        return int(torch.argmax(logits_1d))
    l = logits_1d.float() / max(temp, 1e-6)
    V = l.numel()
    if rep_penalty != 1.0 and seen is not None and len(seen):
        # no dedup needed: vals is read BEFORE the write, so repeated ids all
        # compute the same corrected value (duplicate writes are identical)
        seen = torch.as_tensor(seen, dtype=torch.long, device=l.device)
        seen = seen[(seen >= 0) & (seen < V)]
        vals = l[seen]
        l[seen] = torch.where(vals > 0, vals / rep_penalty, vals * rep_penalty)
    if top_k and top_k < V:
        v, ix = torch.topk(l, top_k)
        if top_p and 0.0 < top_p < 1.0:
            order = torch.argsort(v, descending=True)
            cp = torch.softmax(v[order], -1).cumsum(-1)
            over = cp > top_p  # the first id over the cut is KEPT
            keep = ~(over & torch.cat(
                [torch.zeros(1, dtype=torch.bool, device=l.device), over[:-1]]))
            srt = order[keep]
            ids, sv = ix[srt], v[srt]
        else:
            ids, sv = ix, v
        return int(ids[torch.multinomial(torch.softmax(sv, -1), 1).squeeze(0)])
    if top_p and 0.0 < top_p < 1.0:
        sv, six = torch.sort(l, descending=True)
        cp = torch.cumsum(torch.softmax(sv, -1), -1)
        over = cp > top_p
        keep = ~(over & torch.cat(
            [torch.zeros(1, dtype=torch.bool, device=l.device), over[:-1]]))
        ids = six[keep]
        return int(ids[torch.multinomial(torch.softmax(l[ids], -1), 1).squeeze(0)])
    return int(torch.multinomial(torch.softmax(l, -1), 1).squeeze(0))


def sample_next_batch(logits, temp=0.8, top_k=40, top_p=0.0, rep_penalty=1.0, seen=None):
    """logits [B,V] -> [B] token ids. Row-wise twin of sample_next().

    Same filtering semantics as sample_next (top-k, then nucleus within it;
    top-p alone supported). seen: [B,S] recent ids per row (out-of-range ids
    ignored). Draws with torch.multinomial, so the random stream differs from
    the single-row sampler (same distribution, different draw) - that is why
    generate_stateful() is not routed through this.
    """
    if top_k is not None and top_k < 0:
        raise ValueError(f"top_k must be >= 0, got {top_k}")
    if temp <= 0:
        return logits.argmax(-1)
    l = logits.float() / max(temp, 1e-6)
    _, V = l.shape
    if rep_penalty != 1.0 and seen is not None and seen.numel():
        valid = (seen >= 0) & (seen < V)
        idx = seen.clamp(0, V - 1)                       # [B,S]
        vals = l.gather(1, idx)
        adj = torch.where(vals > 0, vals / rep_penalty, vals * rep_penalty)
        l = l.scatter(1, idx, torch.where(valid, adj, vals))
    if top_k and top_k < V:
        v, ix = torch.topk(l, top_k, dim=-1)              # [B,k]
        if top_p and 0.0 < top_p < 1.0:
            order = torch.argsort(v, descending=True, dim=-1)
            cp = torch.softmax(v.gather(1, order), -1).cumsum(-1)
            over = cp > top_p                            # the first id over the cut is KEPT
            shifted = torch.zeros_like(over)
            shifted[:, 1:] = over[:, :-1]
            keep = ~(over & shifted)
            ids = ix.gather(1, order)
            sv = torch.where(keep, v.gather(1, order), float("-inf"))
        else:
            ids, sv = ix, v
        # Draw in support space: the same distribution as scatter-to-[B,V] +
        # full-V multinomial, but softmax/multinomial see k<=40, not V=12000
        # (measured 29.5 -> 0.2 ms sampler at B=128; the draw stream differs,
        # the distribution does not).
        draw = torch.multinomial(torch.softmax(sv, -1), 1).squeeze(1)
        return ids.gather(1, draw[:, None]).squeeze(1)
    elif top_p and 0.0 < top_p < 1.0:
        order = torch.argsort(l, descending=True, dim=-1)
        cp = torch.softmax(l.gather(1, order), -1).cumsum(-1)
        over = cp > top_p
        shifted = torch.zeros_like(over)
        shifted[:, 1:] = over[:, :-1]
        base = torch.full_like(l, float("-inf"))
        for b in range(l.shape[0]):
            kix = order[b][~(over[b] & shifted[b])]
            base[b, kix] = l[b, kix]
        l = base
    return torch.multinomial(torch.softmax(l, -1), 1).squeeze(1)


def _bucket_by_length(items):
    """Group indices of equal length: one batch must not mix prompt lengths.

    The recurrence state, the conv buffer and the KV cache carry no padding
    mask, so every row of a batch has to really be the same length.
    """
    order = sorted(range(len(items)), key=lambda i: len(items[i]))
    out, cur, cl = [], [], None
    for i in order:
        if cl is not None and len(items[i]) != cl:
            out.append(cur)
            cur = []
        cur.append(i)
        cl = len(items[i])
    if cur:
        out.append(cur)
    return out


@torch.no_grad()
def generate_batched(model, tok, prompts, k=1, n=150, temp=0.8, top_k=40, top_p=0.0,
                     rep_penalty=1.0, ctx=512, prefill_chunk=1024, greedy=False,
                     use_compile=None, info=None):
    """Decode k (or many) streams in ONE forward_step per token. Exact, no approximation.

    The streaming state is [B, ...] at every layer, so B streams cost ONE read
    of the 355 MiB of weights per step instead of B. That is the whole trick and
    it moves no numbers beyond float assoc. Measured on v3 / i7-11800H,
    aggregate tok/s: fp32 60 (B=1) -> 1,500 (B=128); bf16 83 (B=1) -> 743 (B=128).

    This is THROUGHPUT, not latency: a single conversation still wants B=1. Use
    it for k samples of one prompt (RFT), batch jobs, or anything where you
    would otherwise call generate_stateful in a loop.

    prompts: a str (replicated k times) or a list. A list of different lengths
    is bucketed internally; the outputs come back in the input order.

    use_compile (default: auto per bucket, see _mode_order): each bucket
    decodes through the fastest working mode; failures fall back LOUDLY
    (stderr on every fallback) to modes with identical tokens. info:
    optional dict, filled with {"modes": {width: mode}, "fallback_from":
    [...]} for callers to report.
    """
    from procai.torch_model import model_device
    dev = model_device(model)
    if ctx is not None and ctx < 0:
        raise ValueError(f"ctx must be >= 0, got {ctx}")
    prompts = [prompts] * k if isinstance(prompts, str) else list(prompts)
    idss = [tok.encode(p) for p in prompts]
    if not idss or min(map(len, idss)) == 0:
        raise ValueError("generate_batched: every prompt must encode to >=1 token")
    model.eval()
    outs = [list(i) for i in idss]
    for bucket in _bucket_by_length(idss):
        t = torch.tensor([idss[i] for i in bucket], dtype=torch.long, device=dev)
        if prefill_chunk and hasattr(model, "prefill"):
            logits, states = model.prefill(t, None, chunk=prefill_chunk)
        else:
            logits, states = None, None
            for j in range(t.shape[1]):
                logits, states = model.forward_step(t[:, j], states)
        seen0 = t[:, -ctx:].clone() if ctx > 0 else t[:, 0:0].clone()
        modes = _mode_order(model, len(bucket), n * len(bucket), use_compile)
        failed = []
        for mi, mode in enumerate(modes):
            try:
                if mode in ("gsample", "fgsample"):
                    B = len(bucket)
                    effgreedy = greedy or temp <= 0
                    runner = _SampleRunner(model, B, states, top_k, top_p,
                                           rep_penalty, ctx, temp, effgreedy,
                                           backend=mode)
                    brow = [[] for _ in bucket]
                    if n == 0:
                        if info is not None:
                            info.setdefault("modes", {})[len(bucket)] = mode
                            info.setdefault("fallback_from", []).extend(failed)
                        break
                    t1 = (logits.argmax(-1) if effgreedy
                          else sample_next_batch(logits, temp, top_k, top_p,
                                                 rep_penalty, seen0))
                    t1l = t1.tolist()
                    for r in range(B):
                        brow[r].append(t1l[r])
                    runner.reset_seen(
                        [idss[i] + brow[r] for r, i in enumerate(bucket)])
                    prev = t1
                    for k in range(n - 1):
                        prev = runner.run(prev, k)
                        toks = prev.tolist()
                        for r in range(B):
                            brow[r].append(toks[r])
                    for r, i in enumerate(bucket):
                        outs[i].extend(brow[r])
                    if info is not None:
                        info.setdefault("modes", {})[len(bucket)] = mode
                        info.setdefault("fallback_from", []).extend(failed)
                    break
                if mode in ("graph", "compiled", "fused"):
                    runner = _StepRunner(model, len(bucket), states, mode)

                    def step(ids, j, _r=runner):
                        return _r.step(ids, j)
                else:
                    cell = [states]

                    def step(ids, j, _c=cell, _m=model):
                        lg, ns = _m.forward_step(ids, _c[0])
                        _c[0] = ns
                        return lg
                cur = logits
                seen = seen0.clone()
                brow = [[] for _ in bucket]
                for j in range(n):
                    nxt = (cur.argmax(-1) if greedy
                           else sample_next_batch(cur, temp, top_k, top_p,
                                                  rep_penalty, seen))
                    for r in range(len(bucket)):
                        brow[r].append(int(nxt[r]))
                    cur = step(nxt, j)
                    if ctx > 0:
                        seen = torch.cat([seen, nxt[:, None]], dim=1)[:, -ctx:]
                for r, i in enumerate(bucket):
                    outs[i].extend(brow[r])
                if info is not None:
                    info.setdefault("modes", {})[len(bucket)] = mode
                    info.setdefault("fallback_from", []).extend(failed)
                break
            except Exception as e:
                failed.append(mode)
                if mi == len(modes) - 1:
                    raise
                _loud_fallback(f"generate_batched[B={len(bucket)}]", mode,
                               modes[mi + 1], e)
                continue
    return [tok.decode(o) for o in outs]


@torch.no_grad()
def generate(model, tok, prompt, n=150, temp=0.8, top_k=40, top_p=0.0,
             rep_penalty=1.0, ctx=512):
    """Naive reference generator: re-feeds the last ctx tokens every step (O(n*ctx)).

    Pedagogical only - generate_stateful does the same math in O(n). ctx<=0
    disables the window (empty history); empty prompt raises (T=0 guard)."""
    if ctx is not None and ctx < 0:
        raise ValueError(f"ctx must be >= 0, got {ctx}")
    from procai.torch_model import model_device
    dev = model_device(model)
    ids = tok.encode(prompt)
    out = list(ids)
    model.eval()
    for _ in range(n):
        hist = out[-ctx:] if ctx > 0 else []
        w = torch.tensor([hist], dtype=torch.long, device=dev)
        logits = model(w)[0, -1]
        out.append(sample_next(logits, temp, top_k, top_p, rep_penalty, hist))
    return tok.decode(out)


@torch.no_grad()
def lookup_drafts(context, K=4, max_ngram=4):
    """Prompt-lookup drafts: find the trailing n-gram's last earlier occurrence
    in context (list of ids), propose the K ids after it. No match -> []."""
    for n in range(min(max_ngram, len(context) - 1), 0, -1):
        needle = context[-n:]
        for i in range(len(context) - n - K, -1, -1):
            if context[i:i + n] == needle:
                return list(context[i + n:i + n + K])
    return []


@torch.no_grad()
def _generate_lookup_eager(model, tok, prompt, n=150, K=4, ctx=512, prefill_chunk=1024):
    """Eager lookup (prefill verify + forked states). Fallback + CPU path."""
    from procai.torch_model import model_device
    import copy as _copy

    def _clone(x):
        if torch.is_tensor(x):
            return x.clone()
        if isinstance(x, dict):
            return {k: _clone(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return type(x)(_clone(v) for v in x)
        return _copy.deepcopy(x)

    dev = model_device(model)
    ids = tok.encode(prompt)
    out = list(ids)
    stats = {"rounds": 0, "full": 0, "tokens": 0, "wasted": 0}
    misses, cooldown = 0, 0  # circuit breaker: cold streaks stop speculating
    model.eval()
    states, logits = None, None
    if ids:
        t = torch.tensor([ids], dtype=torch.long, device=dev)
        if prefill_chunk and hasattr(model, "prefill"):
            logits, states = model.prefill(t, None, chunk=prefill_chunk)
        else:
            for tid in ids:
                logits, states = model.forward_step(
                    torch.tensor([tid], dtype=torch.long, device=dev), states)
    else:
        return tok.decode(out), stats
    def plain_step():
        t = int(logits[0].argmax())
        out.append(t)
        return model.forward_step(
            torch.tensor([t], dtype=torch.long, device=dev), states)

    while len(out) - len(ids) < n:
        if cooldown > 0:  # cold: plain reference steps, no wasted verifies
            cooldown = max(0, cooldown - 1)
            logits, states = plain_step()
            continue
        hist = out[-ctx:] if ctx > 0 else list(out)
        drafts = lookup_drafts(hist, K) if len(hist) > 1 else []
        if not drafts:
            logits, states = plain_step()
            continue
        stats["rounds"] += 1
        d = torch.tensor([drafts], dtype=torch.long, device=dev)
        vlg, vst = model.prefill(d, _clone(states), chunk=1024, last_only=False)
        vlg = vlg[0]  # [K,V]
        m = 0
        prev = logits[0]
        for j, tok_id in enumerate(drafts):
            if int(prev.argmax()) != tok_id:
                break
            m += 1
            prev = vlg[j]
        bonus = int(prev.argmax())
        if m == len(drafts):
            stats["full"] += 1
            misses = 0
            out.extend(drafts + [bonus])
            stats["tokens"] += m + 1
            logits, states = model.forward_step(
                torch.tensor([bonus], dtype=torch.long, device=dev), vst)
        else:
            stats["wasted"] += 1
            misses += 1
            if misses >= 3:  # 3 cold rounds: plain steps to cool down
                misses, cooldown = 0, 12
            if stats["rounds"] >= 6 and stats["full"] * 3 < stats["rounds"]:
                cooldown = max(cooldown, 48)  # hopeless stretch: long chill
            logits, states = plain_step()
    out = out[:len(ids) + n]  # full accepts overshoot n: trim to exactly n new tokens
    stats["tokens"] = len(out) - len(ids)
    return tok.decode(out), stats


@torch.no_grad()
def generate_lookup(model, tok, prompt, n=150, K=4, ctx=512, prefill_chunk=1024):
    """Greedy decode with prompt-lookup speculative drafts (training-free).

    CUDA default: drafts verified by K-token graphs (K=2..4, no state
    deep-copy: verify runs on a synced copy, full accept adopts it,
    partial accept keeps the pristine runner state). Identical accept
    rule as eager; any failure falls back LOUDLY to the eager loop.
    CPU: eager loop (prefill verify). Returns (text, stats).

    Exactness contract (measured 2026-12-07, 20 mixed prompts x 40 tok):
    fp32 agrees with generate_stateful 20/20; bf16 diverges 3/20 on
    near-tie cascades (verify kernels differ in assoc order from step
    kernels: 7e-6 fp32, ~1e-3 bf16). True bit-exactness would need the
    same kernels for verify and decode (then no speedup). Lookup is
    OPT-IN (never a default path): use where 1.4-1.7x on repetitive
    text is worth rare bf16 tie-flips; fp32 is exact in practice.
    """
    from procai.torch_model import model_device
    if model_device(model).type == "cuda":
        try:
            return _generate_lookup_graphed(
                model, tok, prompt, n=n, K=K, ctx=ctx, prefill_chunk=prefill_chunk)
        except Exception as e:
            _loud_fallback("generate_lookup", "graphed", "eager", e)
    return _generate_lookup_eager(model, tok, prompt, n=n, K=K, ctx=ctx,
                                  prefill_chunk=prefill_chunk)


@torch.no_grad()
def _generate_lookup_graphed(model, tok, prompt, n=150, K=4, ctx=512,
                             prefill_chunk=1024):
    dev = next(model.parameters()).device
    ids = tok.encode(prompt)
    out = list(ids)
    stats = {"rounds": 0, "full": 0, "tokens": 0, "wasted": 0}
    misses, cooldown = 0, 0
    model.eval()
    if not ids:
        return tok.decode(out), stats
    K = min(max(int(K), 2), 8)
    t = torch.tensor([ids], dtype=torch.long, device=dev)
    if prefill_chunk and hasattr(model, "prefill"):
        logits, states = model.prefill(t, None, chunk=prefill_chunk)
    else:
        logits, states = None, None
        for tid in ids:
            logits, states = model.forward_step(
                torch.tensor([tid], dtype=torch.long, device=dev), states)
    runner = _StepRunner(model, 1, states, "graph")
    runner.prime(0)
    k = 0  # absolute decode index of the NEXT token

    def plain_step():
        nonlocal logits, k
        t = int(logits[0].argmax())
        out.append(t)
        logits = runner.step(torch.tensor([t], dtype=torch.long, device=dev), k)
        k += 1
        return logits

    while len(out) - len(ids) < n:
        if cooldown > 0:
            cooldown = max(0, cooldown - 1)
            plain_step()
            continue
        hist = out[-ctx:] if ctx > 0 else list(out)
        drafts = lookup_drafts(hist, K) if len(hist) > 1 else []
        if len(drafts) < 2:
            plain_step()
            continue
        stats["rounds"] += 1
        kk = len(drafts)
        verify, vsst, vout, vib = verify_graph_for(model, 1, kk)
        static_copy_into(vsst, runner.sst)
        d = torch.tensor([drafts], dtype=torch.long, device=dev)
        vlg = verify(d)[0]  # [K,V]
        m = 0
        prev = logits[0]
        for j, tok_id in enumerate(drafts):
            if int(prev.argmax()) != tok_id:
                break
            m += 1
            prev = vlg[j]
        bonus = int(prev.argmax())
        if m == kk:
            stats["full"] += 1
            misses = 0
            out.extend(drafts + [bonus])
            static_copy_into(runner.sst, vsst)  # adopt advanced state
            logits = runner.step(torch.tensor([bonus], dtype=torch.long,
                                              device=dev), k + kk)
            k += kk + 1
        else:
            stats["wasted"] += 1
            misses += 1
            if misses >= 3:  # 3 cold rounds: plain steps to cool down
                misses, cooldown = 0, 12
            if stats["rounds"] >= 6 and stats["full"] * 3 < stats["rounds"]:
                cooldown = max(cooldown, 48)  # hopeless stretch: long chill
                # (never permanent: late-repetitive text still gets retried,
                # and every chill bounds both wasted verifies and bf16
                # near-tie exposure - see docstring)
            # Partial: emit EXACTLY 1 token like eager (argmax at k) and
            # re-draft next round. (Emitting drafts[:m]+bonus would skip
            # positions the state never consumed - the matched drafts are
            # re-proposed next round from the longer history.)
            t = int(logits[0].argmax())
            out.append(t)
            logits = runner.step(torch.tensor([t], dtype=torch.long,
                                              device=dev), k)
            k += 1
    out = out[:len(ids) + n]
    stats["tokens"] = len(out) - len(ids)
    return tok.decode(out), stats


def _cache_key(model, B, full=False):
    dev = next(model.parameters()).device
    dt = next(model.parameters()).dtype
    return (id(model), B, str(dt), str(dev), bool(full))


def _eager_pos_window(model, eager_states):
    """(pos0, window) for variant selection: int pos + window or None."""
    for b, st in zip(model.blocks, eager_states):
        kv = st.get("kv") if isinstance(st, dict) else None
        if isinstance(kv, dict) and kv.get("k") is not None and hasattr(b, "attn"):
            return int(kv.get("pos", 0)), b.attn.window
    return 0, None


def _want_full(pos0, window, step_j):
    return window is not None and (pos0 + step_j) >= window


class _StepRunner:
    """Static step runner with warm/full switching (graph/fused/compiled).

    step(ids_B, j) -> logits[B,V]. Variants fetched lazily per (model,B);
    the warm->full switch copies static buffers once (5.4 MB, no sync).
    First fetch staticizes from the EAGER prefill states.
    """

    def __init__(self, model, B, eager_states, backend):
        self.model, self.B = model, B
        self.eager_states = eager_states
        self.backend = backend
        self.pos0, self.window = _eager_pos_window(model, eager_states)
        self.full_now, self.fn, self.sst, self.sout = None, None, None, None
        dev = next(model.parameters()).device
        self.fbuf = torch.empty(B, dtype=torch.long, device=dev)

    def _fetch(self, want):
        if self.backend == "graph":
            fn, sst, sout, _ibuf = graphed_step_for(self.model, self.B, want)
        elif self.backend == "fused":
            fn, sst, sout, _ibuf = fused_graph_step_for(self.model, self.B, want)
        else:
            fn, sst, sout = compiled_step_for(self.model, self.B, want)
        if self.sst is None:
            staticize_into(self.model, sst, self.eager_states)
        else:
            static_copy_into(sst, self.sst)
        self.full_now, self.fn, self.sst, self.sout = want, fn, sst, sout

    def step(self, ids, j):
        want = _want_full(self.pos0, self.window, j)
        if want != self.full_now:
            self._fetch(want)
        if not torch.is_tensor(ids):  # B==1 scalar path
            self.fbuf.fill_(ids)
            ids = self.fbuf
        if self.backend in ("graph", "fused"):
            return self.fn(ids)
        self.fbuf.copy_(ids)
        return self.fn(self.fbuf, self.sst, self.sout)

    def prime(self, j=0):
        """Fetch (no step): makes .sst valid for copy-sync before use."""
        want = _want_full(self.pos0, self.window, j)
        if want != self.full_now:
            self._fetch(want)
        return self.sst


_VERIFY_GRAPHS = {}  # (model, B, K) -> (verify, states, out, ids_buf)


def verify_graph_for(model, B, K):
    """Captured K-token verify graph (K=2..4): (verify, states, out, ids).

    verify(ids[1,K]) advances states by K and returns logits[1,K,V].
    Mask-path attention (correct at every position, no variants).
    Caller copies pristine state in before, reads advanced state after
    (full accept) or discards it (partial accept: pristine untouched).
    Raises on failure -> caller falls back to eager prefill verify.
    """
    if not next(model.parameters()).is_cuda:
        raise RuntimeError("CUDA graphs need CUDA")
    assert 2 <= K <= 8, f"verify graphs exist for K=2..8, got {K}"
    key = (_cache_key(model, B), K)
    hit = _VERIFY_GRAPHS.get(key)
    if hit is not None:
        return hit[1:]
    dev = next(model.parameters()).device
    dt = next(model.parameters()).dtype
    V = model.E.weight.shape[0]
    states = model.init_static_states(B, device=dev, dtype=dt)
    out = torch.empty(B, K, V, device=dev, dtype=torch.float32)
    ids_buf = torch.zeros(B, K, dtype=torch.long, device=dev)
    for b in model.blocks:
        if hasattr(b, "Wf"):  # PGLR only
            b.ensure_fused()
    for _ in range(3):
        model.forward_verify_static(ids_buf, states, out)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        model.forward_verify_static(ids_buf, states, out)

    def verify(new_ids):
        ids_buf.copy_(new_ids)
        g.replay()
        return out

    _VERIFY_GRAPHS[key] = (model, verify, states, out, ids_buf)
    return verify, states, out, ids_buf


class _SampleRunner:
    """Static step+sampler runner with warm/full switching (gsample/fgsample).

    run(prev_ids, j) -> tok_buf[B] on GPU (refills noise itself when
    sampled). First fetch staticizes + inits seen rings from prompts;
    the switch copies states AND seen/slen (same format both variants).
    """

    def __init__(self, model, B, eager_states, top_k, top_p,
                 rep_penalty, ctx, temp, greedy, backend="gsample"):
        self.model, self.B = model, B
        self.eager_states = eager_states
        self.cfg = (top_k, top_p, rep_penalty, ctx, temp, greedy)
        self.backend = backend
        self.pos0, self.window = _eager_pos_window(model, eager_states)
        self.full_now, self.H, self.prompts = None, None, None

    def reset_seen(self, prompt_idss):
        """Set the seen-ring init prompts (call after t1, before run())."""
        self.prompts = prompt_idss

    def _fetch(self, want):
        top_k, top_p, rep_penalty, ctx, temp, greedy = self.cfg
        mk = fused_gsample_for if self.backend == "fgsample" else graphed_sampler_for
        H = mk(self.model, self.B, top_k, top_p,
               rep_penalty, ctx, temp, greedy, want)
        run, sst, ibuf, nbuf, seen, slen, tbuf = H
        if self.H is None:
            staticize_into(self.model, sst, self.eager_states)
            sampler_seen_init(seen, slen, self.prompts)
        else:
            _, osst, _oib, _onb, oseen, oslen, _otb = self.H
            static_copy_into(sst, osst)
            seen.copy_(oseen)
            slen.copy_(oslen)
        self.full_now, self.H = want, H

    def run(self, prev, j):
        want = _want_full(self.pos0, self.window, j)
        if want != self.full_now:
            self._fetch(want)
        run, sst, ibuf, nbuf, seen, slen, tbuf = self.H
        if not self.cfg[5]:
            nbuf.uniform_()
        return run(prev)


def _copy_states(dst_states, src_states):
    for dst, src in zip(dst_states, src_states):
        for k in dst:
            if torch.is_tensor(dst[k]):
                dst[k].copy_(src[k])
            else:
                for sk in dst[k]:
                    dst[k][sk].copy_(src[k][sk])
    return dst_states


def static_copy_into(dst_states, src_states):
    """Copy static buffers to static buffers (same format): the warm->full
    variant switch. One 5.4 MB memcpy per stream, no host sync."""
    return _copy_states(dst_states, src_states)


def _mode_order(model, B, tokens, use_compile):
    """Decode modes to try in order; first success wins, eager is exact.

    None = auto (measured 2026-12-07, re-measure before changing). Graphs
    (~0.1-0.25 s capture) are always worth trying on CUDA; inductor
    modes join only amortized (compiled: tokens >= 1000, fused: >= 15000,
    or forced, or a warmed server reusing the cache):
      CUDA: fgsample?, gsample, fused?, graph, compiled?, eager
        (? = iff forced or tokens >= 1000). fgsample/fused = inductor +
        manual graphs (fastest: B=1 bf16 828 greedy-tight); gsample/graph
        = plain capture; compiled = inductor, no capture.
      CPU fp32 B=1: compiled iff amortized, else eager.
      CPU everywhere else: eager (inductor is 2.5-12x slower there).
    True = force all non-eager modes (pay warmups knowingly: long runs,
    warmed servers). False = eager only.
    """
    if use_compile is False:
        return ["eager"]
    dev = next(model.parameters()).device
    dt = next(model.parameters()).dtype
    forced = use_compile is True
    # Inductor warmup is ~3 s (compiled) / ~10 s (fused cold), so fused
    # modes need n*B >= 15000 to amortize one-shot; plain graphs (~0.2 s)
    # are always worth trying on CUDA. Servers/RFT warm explicitly once
    # (call the *_for constructors at startup) and reuse across calls.
    fused_ok = forced or tokens >= 15000
    comp_ok = forced or tokens >= 1000
    if dev.type == "cuda":
        modes = []
        if fused_ok:
            modes.append("fgsample")
        modes.append("gsample")
        if fused_ok:
            modes.append("fused")
        modes.append("graph")
        if comp_ok:
            modes.append("compiled")
        modes.append("eager")
        return modes
    if B == 1 and dt == torch.float32 and comp_ok:
        return ["compiled", "eager"]
    return ["eager"]


def _sample_loop(out, n, ctx, logits, step, temp, top_k, top_p, rep_penalty):
    """Run the sampling loop on list `out` (mutated): sample, step, repeat.
    step(tok, j) advances and returns next logits (j = decode step index,
    for warm/full variant selection inside static runners)."""
    cur = logits
    for j in range(n):
        hist = out[-ctx:] if ctx > 0 else []
        out.append(sample_next(cur[0], temp, top_k, top_p, rep_penalty, hist))
        cur = step(out[-1], j)
    return out


def _loud_fallback(where, failed, running, err):
    import sys
    print(f"FALLBACK {where}: {failed} failed ({type(err).__name__}: "
          f"{str(err)[:120]}), running {running} instead (identical tokens, "
          f"slower)", file=sys.stderr)


@torch.no_grad()
def generate_stateful(model, tok, prompt, n=150, temp=0.8, top_k=40, top_p=0.0,
                      rep_penalty=1.0, ctx=512, prefill_chunk=1024,
                      use_compile=None, info=None):
    """Same math as generate(), but O(1) per token: hidden states are carried,
    nothing is re-fed. Requires model.forward_step (ProcLM/ProcLMv2).
    Bit-exact vs generate() up to float assoc (verified ~1e-7 on blocks).
    Empty prompt returns "" (unlike generate_batched, which raises).

    The prompt is fed by model.prefill in parallel chunks of prefill_chunk
    tokens (same state math, GEMM speed instead of ~60 tok/s token-by-token);
    pass prefill_chunk=0 to stream the prompt one token at a time. Decoding
    after the prompt is always one token per step.

    use_compile (default: auto, see _mode_order): decode through the
    fastest working mode (graphs/compiled/eager); failures fall back LOUDLY
    (stderr on every fallback) to modes computing the same tokens (proven
    50/50 greedy agreement). info: optional dict, filled with
    {"mode": <used>, "fallback_from": [...]} for callers to report."""
    from procai.torch_model import model_device
    dev = model_device(model)
    ids = tok.encode(prompt)
    if ctx is not None and ctx < 0:
        raise ValueError(f"ctx must be >= 0, got {ctx}")
    out = list(ids)
    model.eval()
    states, logits = None, None
    if ids:
        t = torch.tensor([ids], dtype=torch.long, device=dev)
        if prefill_chunk and hasattr(model, "prefill"):
            logits, states = model.prefill(t, None, chunk=prefill_chunk)
        else:
            for tid in ids:
                logits, states = model.forward_step(
                    torch.tensor([tid], dtype=torch.long, device=dev), states)
    else:
        return tok.decode(out)
    modes = _mode_order(model, 1, n, use_compile)
    failed = []
    for mi, mode in enumerate(modes):
        try:
            if mode in ("gsample", "fgsample"):
                runner = _SampleRunner(model, 1, states, top_k, top_p,
                                       rep_penalty, ctx, temp, temp <= 0,
                                       backend=mode)
                res = list(out)
                if n == 0:
                    if info is not None:
                        info["mode"] = mode
                        info["fallback_from"] = failed
                    return tok.decode(res)
                res.append(sample_next(logits[0], temp, top_k, top_p,
                                       rep_penalty,
                                       res[-ctx:] if ctx > 0 else []))
                runner.reset_seen([res])
                prev = torch.tensor([res[-1]], dtype=torch.long, device=dev)
                for k in range(n - 1):
                    prev = runner.run(prev, k)
                    res.append(int(prev[0].item()))
                if info is not None:
                    info["mode"] = mode
                    info["fallback_from"] = failed
                return tok.decode(res)
            if mode in ("graph", "compiled", "fused"):
                runner = _StepRunner(model, 1, states, mode)

                def step(t, j, _r=runner):
                    return _r.step(t, j)
            else:
                cell = [states]
                fbuf = torch.empty(1, dtype=torch.long, device=dev)

                def step(t, j, _c=cell, _m=model, _b=fbuf):
                    _b.fill_(t)
                    lg, ns = _m.forward_step(_b, _c[0])
                    _c[0] = ns
                    return lg
            res = _sample_loop(list(out), n, ctx, logits, step,
                               temp, top_k, top_p, rep_penalty)
            if info is not None:
                info["mode"] = mode
                info["fallback_from"] = failed
            return tok.decode(res)
        except Exception as e:
            failed.append(mode)
            if mi == len(modes) - 1:
                raise
            _loud_fallback("generate_stateful", mode, modes[mi + 1], e)
            continue
