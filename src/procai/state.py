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
    if isinstance(x, tuple):
        return tuple(_map(v, fn) for v in x)
    if isinstance(x, list):
        return [_map(v, fn) for v in x]
    return x  # ints (kv "pos"), None (hybrid "h")


def state_numel(states):
    n = 0
    stack = [states]
    while stack:
        x = stack.pop()
        if torch.is_tensor(x):
            n += x.numel()
        elif isinstance(x, dict):
            stack.extend(x.values())
        elif isinstance(x, (list, tuple)):
            stack.extend(x)
    return n


def save_state(path, states, logits, meta=None):
    """states: list from prefill/forward_step; logits: [B,V] for the NEXT token."""
    meta = dict(meta or {})
    meta["state_fp"] = sorted(
        f"{i}:{k}:{tuple(v.shape)}:{v.dtype}" if torch.is_tensor(v) else f"{i}:{k}:{v!r}"
        for i, blk in enumerate(states)
        for k, v in (blk.items() if isinstance(blk, dict) else [("t", blk)]))
    payload = {"format": FORMAT,
               # .clone(): slices (the conv buffer, the KV window) are views into a much
               # bigger tensor, and torch.save writes the WHOLE underlying storage
               # (measured: 14 MB on disk for 5.4 MB of numbers)
               "states": _map(states, lambda t: t.detach().cpu().clone()),
               "logits": logits.detach().cpu().clone(),
               "meta": meta}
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
    if logits.shape[0] != 1:
        raise ValueError(f"repeat_state needs batch 1, got {logits.shape[0]}")
    def rep(t):
        return t.expand(k, *t.shape[1:]).contiguous()
    return _map(states, rep), rep(logits)


@torch.no_grad()
def continue_from(model, states, logits, n, temp=0.8, top_k=40, top_p=0.0, greedy=False):
    """Decode n tokens for every stream in (states, logits). -> ([B][n] ids, states).

    The same loop generate_batched runs after its prefill, minus the prompt.
    No repetition penalty (the prompt history is not in the file) - callers
    porting generate_batched(rep_penalty!=1) must account for the difference.
    """
    from procai.sample import sample_next_batch
    from procai.torch_model import HybridBlock
    if len(states) != len(model.blocks):
        raise ValueError(f"state has {len(states)} blocks, model has {len(model.blocks)}")
    for i, (b, st) in enumerate(zip(model.blocks, states)):
        if isinstance(b, HybridBlock) and not (isinstance(st, dict) and st.get("kv") is not None):
            raise ValueError(f"block {i}: hybrid block but state has no KV cache (v1 state in v2 model?)")
    dev = next(model.parameters()).device
    states = _map(states, lambda t: t.to(dev))
    logits = logits.to(dev)
    mdtype = next(model.parameters()).dtype
    for blk in states:
        for v in (blk.values() if isinstance(blk, dict) else [blk]):
            if torch.is_tensor(v) and v.dtype != mdtype:
                raise ValueError(f"state dtype {v.dtype} != model dtype {mdtype} "
                                 f"(re-save the state under the current dtype)")
    outs = [[] for _ in range(logits.shape[0])]
    for _ in range(n):
        nxt = (logits.argmax(-1) if greedy
               else sample_next_batch(logits, temp, top_k, top_p, 1.0, None))
        for r in range(len(outs)):
            outs[r].append(int(nxt[r]))
        logits, states = model.forward_step(nxt, states)
    return outs, states
