"""Save, load and fork a conversation's streaming state.

The whole "memory" of a ProcLM conversation is the list of per-block states that
`prefill` / `forward_step` carry: a conv buffer, one recurrence vector per PGLR
block, a 512-entry KV cache per attention block. On v3/v3.1 (same arch) that is ~1.35M numbers
(~5.4 MB in fp32) however long the prompt was, so a conversation can be written
to a file, restored later (even on another machine), or copied k times to branch
into k continuations - without re-reading a single prompt token.

The file holds only tensors, ints and None, so it loads with weights_only=True.
"""
import torch

FORMAT = 1


def _map(x, fn):
    if torch.is_tensor(x):
        return fn(x)
    if isinstance(x, dict):
        return {k: _map(v, fn) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_map(v, fn) for v in x]
    return x  # ints (kv "pos"), None (hybrid "h")


def state_numel(states):
    n = [0]
    _map(states, lambda t: n.__setitem__(0, n[0] + t.numel()) or t)
    return n[0]


def save_state(path, states, logits, meta=None):
    """states: list from prefill/forward_step; logits: [B,V] for the NEXT token."""
    payload = {"format": FORMAT,
               # .clone(): slices (the conv buffer, the KV window) are views into a much
               # bigger tensor, and torch.save writes the WHOLE underlying storage
               # (measured: 14 MB on disk for 5.4 MB of numbers)
               "states": _map(states, lambda t: t.detach().cpu().clone()),
               "logits": logits.detach().cpu().clone(),
               "meta": dict(meta or {})}
    torch.save(payload, path)


def load_state(path, device="cpu"):
    """-> (states, logits, meta), tensors moved to device."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck.get("format") != FORMAT:
        raise ValueError(f"{path}: state format {ck.get('format')!r}, expected {FORMAT}")
    return (_map(ck["states"], lambda t: t.to(device)),
            ck["logits"].to(device), ck["meta"])


def repeat_state(states, logits, k):
    """Branch one conversation (batch 1) into k identical ones (batch k)."""
    def rep(t):
        return t.expand(k, *t.shape[1:]).contiguous()
    return _map(states, rep), rep(logits)


@torch.no_grad()
def continue_from(model, states, logits, n, temp=0.8, top_k=40, top_p=0.0, greedy=False):
    """Decode n tokens for every stream in (states, logits). -> ([B][n] ids, states).

    The same loop generate_batched runs after its prefill, minus the prompt.
    """
    from procai.sample import sample_next_batch
    outs = [[] for _ in range(logits.shape[0])]
    for _ in range(n):
        nxt = (logits.argmax(-1) if greedy
               else sample_next_batch(logits, temp, top_k, top_p, 1.0, None))
        for r in range(len(outs)):
            outs[r].append(int(nxt[r]))
        logits, states = model.forward_step(nxt, states)
    return outs, states
