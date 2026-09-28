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
    tokens (same state math, GEMM speed instead of ~53 tok/s token-by-token);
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
