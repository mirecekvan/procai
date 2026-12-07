"""Shared sampling helpers (torch): top-k + top-p (nucleus) + repetition penalty."""
import torch

# Cache of compiled static decode steps: key (id(model), B, dtype, device).
# Per-call compile would be a NET LOSS (3-10 s warmup vs ms saved), so the
# first call in a process pays once and every later call reuses. The model is
# held strongly so id() cannot be recycled under us. Any compile failure
# raises to the caller, whose contract is to fall back to the eager loop.
_COMPILED_STEPS = {}
_FALLBACK_WARNED = False
# Captured CUDA graphs: key _cache_key(model, B) -> (model, replay, states,
# out, ids_buf). Capture costs ~0.1 s (a few warmup replays, no inductor),
# so unlike torch.compile it pays from the first tokens. CUDA-only.
_GRAPHS = {}


def graphed_step_for(model, B):
    """Captured CUDA-graph decode step for this (model, B).

    Returns (replay, states, out, ids_buf): copy next ids into ids_buf,
    call replay(), read logits from out. Raises on any failure (non-CUDA,
    capture error) - callers MUST fall back (compiled, then eager).
    """
    if not next(model.parameters()).is_cuda:
        raise RuntimeError("CUDA graphs need CUDA")
    key = _cache_key(model, B)
    hit = _GRAPHS.get(key)
    if hit is not None:
        return hit[1], hit[2], hit[3], hit[4]
    dev = next(model.parameters()).device
    dt = next(model.parameters()).dtype
    states = model.init_static_states(B, device=dev, dtype=dt)
    out = torch.empty(B, model.E.weight.shape[0], device=dev, dtype=torch.float32)
    ids_buf = torch.zeros(B, dtype=torch.long, device=dev)
    for _ in range(5):  # warmup (caches, autotune) outside capture
        model.forward_step_static(ids_buf, states, out)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        model.forward_step_static(ids_buf, states, out)

    def replay(new_ids):
        ids_buf.copy_(new_ids)
        g.replay()
        return out

    _GRAPHS[key] = (model, replay, states, out, ids_buf)
    return replay, states, out, ids_buf


def compiled_step_for(model, B):
    """Compiled static decode step for this (model, B): (fn, states, out).

    fn(ids[B]) runs one compiled step in place and returns the logits buffer.
    Raises on any failure (no static path, no inductor, fullgraph break) -
    callers MUST fall back to the eager loop, which is bit-comparable.
    """
    key = _cache_key(model, B)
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
    fn = torch.compile(model.forward_step_static, dynamic=False, fullgraph=True)
    with torch.no_grad():  # warmup compile now, not mid-generation
        fn(probe, states, out)
    _COMPILED_STEPS[key] = (model, fn, states, out)
    return fn, states, out


def staticize_into(model, fn_states, eager_states):
    """Copy eager (prefill) states into cached static buffers (no realloc).

    Returns the static states. The cached buffers are per-(model,B): bucket
    changes re-staticize into the right entry via _compiled_step.
    """
    fresh = model.staticize_states(eager_states)
    for dst, src in zip(fn_states, fresh):
        for k in dst:
            if torch.is_tensor(dst[k]):
                dst[k].copy_(src[k])
            else:
                for sk in dst[k]:
                    dst[k][sk].copy_(src[k][sk])
    return fn_states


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
                     use_compile=None):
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

    use_compile (default: auto per bucket - compile strictly where
    measured faster, see _mode_order): each bucket decodes through the
    compiled static step (cached per bucket width) where it wins; any
    failure falls back to the eager loop with identical tokens.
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
        for mi, mode in enumerate(modes):
            try:
                if mode == "graph":
                    replay, sst, sout, ibuf = graphed_step_for(model, len(bucket))
                    staticize_into(model, sst, states)
                    cbuf = torch.empty(len(bucket), dtype=torch.long, device=dev)

                    def step(ids, _r=replay, _b=cbuf):
                        _b.copy_(ids)
                        return _r(_b)
                elif mode == "compiled":
                    cfn, sst, sout = compiled_step_for(model, len(bucket))
                    staticize_into(model, sst, states)
                    cbuf = torch.empty(len(bucket), dtype=torch.long, device=dev)

                    def step(ids, _f=cfn, _s=sst, _o=sout, _b=cbuf):
                        _b.copy_(ids)
                        return _f(_b, _s, _o)
                else:
                    cell = [states]

                    def step(ids, _c=cell, _m=model):
                        lg, ns = _m.forward_step(ids, _c[0])
                        _c[0] = ns
                        return lg
                cur = logits
                seen = seen0.clone()
                brow = [[] for _ in bucket]
                for _ in range(n):
                    nxt = (cur.argmax(-1) if greedy
                           else sample_next_batch(cur, temp, top_k, top_p,
                                                  rep_penalty, seen))
                    for r in range(len(bucket)):
                        brow[r].append(int(nxt[r]))
                    cur = step(nxt)
                    if ctx > 0:
                        seen = torch.cat([seen, nxt[:, None]], dim=1)[:, -ctx:]
                for r, i in enumerate(bucket):
                    outs[i].extend(brow[r])
                break
            except Exception:
                if mi == 0:
                    _note_fallback("generate_batched")
                if mi == len(modes) - 1:
                    raise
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
def generate_lookup(model, tok, prompt, n=150, K=4, ctx=512, prefill_chunk=1024):
    """Greedy decode with prompt-lookup speculative drafts (training-free).

    Each round: propose K drafts by n-gram lookup (free), verify all K in ONE
    parallel prefill, accept the matching prefix + 1 bonus token. Returns
    (text, stats). Bit-exact vs greedy generate_stateful: every emitted token
    is the target model's argmax at its position.

    State rollback without per-position states: full accept continues from the
    verify pass's final state (+1 bonus step); a partial accept discards the
    verify and emits 1 token from a forked copy of the pre-verify state. A
    wasted verify costs ~1 step, so net speedup needs a high full-accept rate
    (repetitive text); on low-match text this can run < 1.0x - measure, and
    fall back to generate_stateful when drafts rarely match.
    """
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
    misses, cooldown, disabled = 0, 0, False  # circuit breaker: cold streaks stop speculating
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
        if disabled or cooldown > 0:  # cold: plain reference steps, no wasted verifies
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
            if misses >= 3:  # 3 cold rounds: plain steps for the next 12 tokens
                misses, cooldown = 0, 12
            if stats["rounds"] >= 12 and stats["full"] * 3 < stats["rounds"]:
                disabled = True  # hopeless text: speculate no more this run
            logits, states = plain_step()
    out = out[:len(ids) + n]  # full accepts overshoot n: trim to exactly n new tokens
    stats["tokens"] = len(out) - len(ids)
    return tok.decode(out), stats


def _cache_key(model, B):
    dev = next(model.parameters()).device
    dt = next(model.parameters()).dtype
    return (id(model), B, str(dt), str(dev))


def _cache_warm(model, B):
    return _cache_key(model, B) in _COMPILED_STEPS


def _mode_order(model, B, tokens, use_compile):
    """Decode modes to try in order; first success wins, eager is exact.

    None = auto (measured 2026-12-07, re-measure before changing):
      CUDA: graphs first (~0.1 s capture, best everywhere: B=1 fp32 391,
        bf16 588; B=128 fp32 12.5k, bf16 33.3k), inductor when amortized
        (cache warm or tokens >= 1000), eager last.
      CPU fp32 B=1: inductor when amortized (79 -> 98), else eager.
      CPU everywhere else: eager (inductor is 2.5-12x slower there).
    True = force the best non-eager mode (graph on CUDA, inductor on CPU
    where proven - never a proven-slower mode). False = eager only.
    """
    if use_compile is False:
        return ["eager"]
    dev = next(model.parameters()).device
    dt = next(model.parameters()).dtype
    forced = use_compile is True
    if dev.type == "cuda":
        modes = ["graph"]
        if forced or _cache_warm(model, B) or tokens >= 1000:
            modes.append("compiled")
        return modes + ["eager"]
    if B == 1 and dt == torch.float32 and (
            forced or _cache_warm(model, B) or tokens >= 1000):
        return ["compiled", "eager"]
    return ["eager"]


def _sample_loop(out, n, ctx, logits, step, temp, top_k, top_p, rep_penalty):
    """Run the sampling loop on list `out` (mutated): sample, step, repeat."""
    cur = logits
    for _ in range(n):
        hist = out[-ctx:] if ctx > 0 else []
        out.append(sample_next(cur[0], temp, top_k, top_p, rep_penalty, hist))
        cur = step(out[-1])
    return out


def _note_fallback(where):
    global _FALLBACK_WARNED
    if not _FALLBACK_WARNED:
        _FALLBACK_WARNED = True
        import sys
        print(f"note: {where}: compiled decode unavailable, eager loop "
              f"(identical math, slower)", file=sys.stderr)


@torch.no_grad()
def generate_stateful(model, tok, prompt, n=150, temp=0.8, top_k=40, top_p=0.0,
                      rep_penalty=1.0, ctx=512, prefill_chunk=1024,
                      use_compile=None):
    """Same math as generate(), but O(1) per token: hidden states are carried,
    nothing is re-fed. Requires model.forward_step (ProcLM/ProcLMv2).
    Bit-exact vs generate() up to float assoc (verified ~1e-7 on blocks).
    Empty prompt returns "" (unlike generate_batched, which raises).

    The prompt is fed by model.prefill in parallel chunks of prefill_chunk
    tokens (same state math, GEMM speed instead of ~60 tok/s token-by-token);
    pass prefill_chunk=0 to stream the prompt one token at a time. Decoding
    after the prompt is always one token per step.

    use_compile (default: auto - compile strictly where measured faster,
    see _mode_order): decode through the compiled static step where it
    wins; any failure falls back to the eager loop, which computes the same
    tokens (proven 50/50 greedy agreement)."""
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
    for mi, mode in enumerate(modes):
        try:
            if mode == "graph":
                replay, sst, sout, ibuf = graphed_step_for(model, 1)
                staticize_into(model, sst, states)
                fbuf = torch.empty(1, dtype=torch.long, device=dev)

                def step(t, _r=replay, _b=fbuf):
                    _b.fill_(t)
                    return _r(_b)
            elif mode == "compiled":
                fn, sst, sout = compiled_step_for(model, 1)
                staticize_into(model, sst, states)
                fbuf = torch.empty(1, dtype=torch.long, device=dev)

                def step(t, _f=fn, _s=sst, _o=sout, _b=fbuf):
                    _b.fill_(t)
                    return _f(_b, _s, _o)
            else:
                cell = [states]

                def step(t, _c=cell, _m=model, _dev=dev):
                    lg, ns = _m.forward_step(
                        torch.tensor([t], dtype=torch.long, device=_dev), _c[0])
                    _c[0] = ns
                    return lg
            res = _sample_loop(list(out), n, ctx, logits, step,
                               temp, top_k, top_p, rep_penalty)
            return tok.decode(res)
        except Exception:
            if mi == 0:
                _note_fallback("generate_stateful")
            if mi == len(modes) - 1:
                raise
            continue
