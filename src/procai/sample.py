"""Shared sampling helpers (torch): top-k + top-p (nucleus) + repetition penalty."""
import numpy as onp
import torch


def sample_next(logits_1d, temp=0.8, top_k=40, top_p=0.0, rep_penalty=1.0, seen=None):
    """logits_1d: [V] torch tensor. Returns int token id. temp<=0 means greedy."""
    if top_k is not None and top_k < 0:
        raise ValueError(f"top_k must be >= 0, got {top_k}")
    if temp <= 0:
        return int(torch.argmax(logits_1d))
    l = logits_1d.float() / max(temp, 1e-6)
    if rep_penalty != 1.0 and seen is not None and len(seen):
        # no dedup needed: vals is read BEFORE the write, so repeated ids all
        # compute the same corrected value (duplicate writes are identical)
        seen = torch.as_tensor(seen, dtype=torch.long, device=l.device)
        seen = seen[(seen >= 0) & (seen < l.numel())]
        vals = l[seen]
        l[seen] = torch.where(vals > 0, vals / rep_penalty, vals * rep_penalty)
    if top_k and top_k < l.numel():
        v, ix = torch.topk(l, top_k)
        if top_p and 0.0 < top_p < 1.0:
            order = torch.argsort(v, descending=True)
            sv = v[order]
            cp = torch.cumsum(torch.softmax(sv, -1), -1)
            k = int((cp > top_p).nonzero()[0]) + 1 if (cp > top_p).any() else top_k
            keep = ix[order[:k]]
            m = torch.full_like(l, float("-inf"))
            m[keep] = l[keep]
            l = m
        else:
            m = torch.full_like(l, float("-inf"))
            m[ix] = v
            l = m
    elif top_p and 0.0 < top_p < 1.0:
        sv, six = torch.sort(l, descending=True)
        cp = torch.cumsum(torch.softmax(sv, -1), -1)
        cut = (cp > top_p).nonzero()
        if cut.numel():
            k = int(cut[0]) + 1
            m = torch.full_like(l, float("-inf"))
            m[six[:k]] = l[six[:k]]
            l = m
    p = torch.softmax(l, -1).cpu().numpy()
    return int(onp.random.choice(len(p), p=p))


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
                     rep_penalty=1.0, ctx=512, prefill_chunk=1024, greedy=False):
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
        seen = t[:, -ctx:].clone() if ctx > 0 else t[:, 0:0].clone()
        for _ in range(n):
            nxt = (logits.argmax(-1) if greedy
                   else sample_next_batch(logits, temp, top_k, top_p, rep_penalty, seen))
            for r, i in enumerate(bucket):
                outs[i].append(int(nxt[r]))
            logits, states = model.forward_step(nxt, states)
            if ctx > 0:
                seen = torch.cat([seen, nxt[:, None]], dim=1)[:, -ctx:]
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


@torch.no_grad()
def generate_stateful(model, tok, prompt, n=150, temp=0.8, top_k=40, top_p=0.0,
                      rep_penalty=1.0, ctx=512, prefill_chunk=1024):
    """Same math as generate(), but O(1) per token: hidden states are carried,
    nothing is re-fed. Requires model.forward_step (ProcLM/ProcLMv2).
    Bit-exact vs generate() up to float assoc (verified ~1e-7 on blocks).
    Empty prompt returns "" (unlike generate_batched, which raises).

    The prompt is fed by model.prefill in parallel chunks of prefill_chunk
    tokens (same state math, GEMM speed instead of ~60 tok/s token-by-token);
    pass prefill_chunk=0 to stream the prompt one token at a time. Decoding
    after the prompt is always one token per step."""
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
    for _ in range(n):
        hist = out[-ctx:] if ctx > 0 else []
        out.append(sample_next(logits[0], temp, top_k, top_p, rep_penalty, hist))
        logits, states = model.forward_step(
            torch.tensor([out[-1]], dtype=torch.long, device=dev), states)
    return tok.decode(out)
