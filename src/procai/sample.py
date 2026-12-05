"""Shared sampling helpers (torch): top-k + top-p (nucleus) + repetition penalty."""
import numpy as onp
import torch


def sample_next(logits_1d, temp=0.8, top_k=40, top_p=0.0, rep_penalty=1.0, seen=None):
    """logits_1d: [V] torch tensor. Returns int token id."""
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

    seen: [B,S] recent ids per row. Draws with torch.multinomial, so the random
    stream differs from the single-row sampler (same distribution, different
    draw) - that is why generate_stateful() is not routed through this.
    """
    l = logits.float() / max(temp, 1e-6)
    _, V = l.shape
    if rep_penalty != 1.0 and seen is not None and seen.numel():
        idx = seen.clamp(0, V - 1)                       # [B,S]
        vals = l.gather(1, idx)
        l = l.scatter(1, idx, torch.where(vals > 0, vals / rep_penalty, vals * rep_penalty))
    if top_k and top_k < V:
        v, ix = torch.topk(l, top_k, dim=-1)              # [B,k]
        if top_p and 0.0 < top_p < 1.0:
            order = torch.argsort(v, descending=True, dim=-1)
            cp = torch.softmax(v.gather(1, order), -1).cumsum(-1)
            over = cp > top_p                            # the first id over the cut is KEPT
            shifted = torch.zeros_like(over)
            shifted[:, 1:] = over[:, :-1]
            ix = ix.gather(1, order).masked_fill(over & shifted, -1)
            keep = ix >= 0
            ix = ix.clamp(min=0)
            l = l.scatter(1, ix, torch.gather(l, 1, ix).masked_fill(~keep, float("-inf")))
        else:
            l = l.scatter(1, ix, v)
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
        seen = t[:, -ctx:].clone()
        for _ in range(n):
            nxt = (logits.argmax(-1) if greedy
                   else sample_next_batch(logits, temp, top_k, top_p, rep_penalty, seen))
            for r, i in enumerate(bucket):
                outs[i].append(int(nxt[r]))
            logits, states = model.forward_step(nxt, states)
            seen = torch.cat([seen[:, 1:], nxt[:, None]], dim=1)
    return [tok.decode(o) for o in outs]


@torch.no_grad()
def generate(model, tok, prompt, n=150, temp=0.8, top_k=40, top_p=0.0,
             rep_penalty=1.0, ctx=512):
    from procai.torch_model import model_device
    dev = model_device(model)
    ids = tok.encode(prompt)
    out = list(ids)
    model.eval()
    for _ in range(n):
        w = torch.tensor([out[-ctx:]], dtype=torch.long, device=dev)
        logits = model(w)[0, -1]
        out.append(sample_next(logits, temp, top_k, top_p, rep_penalty, out[-ctx:]))
    return tok.decode(out)


@torch.no_grad()
def generate_stateful(model, tok, prompt, n=150, temp=0.8, top_k=40, top_p=0.0,
                      rep_penalty=1.0, ctx=512, prefill_chunk=1024):
    """Same math as generate(), but O(1) per token: hidden states are carried,
    nothing is re-fed. Requires model.forward_step (ProcLM/ProcLMv2).
    Bit-exact vs generate() up to float assoc (verified ~1e-7 on blocks).

    The prompt is fed by model.prefill in parallel chunks of prefill_chunk
    tokens (same state math, GEMM speed instead of ~60 tok/s token-by-token);
    pass prefill_chunk=0 to stream the prompt one token at a time. Decoding
    after the prompt is always one token per step."""
    from procai.torch_model import model_device
    dev = model_device(model)
    ids = tok.encode(prompt)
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
        out.append(sample_next(logits[0], temp, top_k, top_p, rep_penalty, out[-ctx:]))
        logits, states = model.forward_step(
            torch.tensor([out[-1]], dtype=torch.long, device=dev), states)
    return tok.decode(out)
