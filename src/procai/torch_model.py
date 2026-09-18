"""PGLR in PyTorch CPU (float32, all cores via OpenMP/MKL).

Same math as src/procai/model.py, but float32 + torch ops:
~5-10x faster per step than autograd/numpy float64, unlocks 30M+ params.
Recurrence stays a T-loop of batched elementwise ops (parallel in B*D);
all heavy lifting is big matmuls that saturate 16 threads.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * self.w


def scan_recurrence(f, i, z):
    """Parallel associative scan for h_t = f_t*h_{t-1} + i_t*z_t (h_{-1}=0).

    Same math as the sequential T-loop (Hillis-Steele, log2(T) vectorized
    rounds instead of T sequential tiny ops). f,i,z: [B,T,D] -> H [B,T,D].
    Out-of-place (autograd-safe), no zeros/where temps: prefix is carried
    via cat, only the folded suffix is recomputed.
    """
    A = f
    Bc = i * z
    # NOTE (verified): associative_scan is only equal here in eager, where its
    # backward allocates ~10GB; under inductor it compiles 2.4x SLOWER than
    # this loop (measured). Loop stays until a proven-faster fused kernel.
    T = f.shape[1]
    s = 1
    while s < T:
        a_cur, a_prev = A[:, s:, :], A[:, :-s, :]
        b_cur, b_prev = Bc[:, s:, :], Bc[:, :-s, :]
        # fold: newA[t] = A[t]*A[t-s], newBc[t] = A[t]*Bc[t-s] + Bc[t]
        A = torch.cat([A[:, :s, :], a_cur * a_prev], dim=1)
        Bc = torch.cat([Bc[:, :s, :], a_cur * b_prev + b_cur], dim=1)
        s *= 2
    return Bc


class ProcBlock(nn.Module):
    FORGET_BIAS = 2.0  # sigmoid(2) ~= 0.88: fresh memory half-life ~5 tokens,
    # not ~1 (sigmoid(0) = 0.5). Same lesson as LSTM forget-bias = 1.0.

    def __init__(self, d, mlp, k=4, pglr=True):
        super().__init__()
        self.pglr = pglr
        self.n1, self.n2, self.n3, self.n4 = (RMSNorm(d) for _ in range(4))
        self.conv = nn.Conv1d(d, d, k, groups=d, padding=k - 1)
        for m in (self.n1, self.n2, self.n3, self.n4):
            nn.init.ones_(m.w)
        if pglr:
            self.Wf = nn.Linear(d, d, bias=True)
            self.Wi = nn.Linear(d, d, bias=True)
            self.Wz = nn.Linear(d, d, bias=False)
            self.Wo = nn.Linear(d, d, bias=False)
            for lin in (self.Wf, self.Wi, self.Wz, self.Wo):
                nn.init.normal_(lin.weight, std=0.02)
            nn.init.zeros_(self.Wf.bias)
            nn.init.zeros_(self.Wi.bias)
            self.Wf.bias.data.fill_(self.FORGET_BIAS)
        self.Wv = nn.Linear(d, d, bias=False)
        self.W1 = nn.Linear(d, mlp, bias=False)
        self.W2 = nn.Linear(mlp, d, bias=False)
        for lin in (self.Wv, self.W1, self.W2):
            nn.init.normal_(lin.weight, std=0.02)
        nn.init.normal_(self.conv.weight, std=0.05)
        nn.init.zeros_(self.conv.bias)

    def mixer(self, hn):
        """Sequence mixer -> y [B,T,D]. Override in HybridBlock."""
        f = torch.sigmoid(self.Wf(hn))
        i = torch.sigmoid(self.Wi(hn))
        z = torch.tanh(self.Wz(hn))
        o = self.Wo(hn)
        H = scan_recurrence(f, i, z)
        return torch.sigmoid(o) * self.n3(H)

    def forward(self, x):
        B, T, D = x.shape
        h = x + self.conv(self.n1(x).transpose(1, 2))[:, :, :T].transpose(1, 2) * 0.5
        y = self.mixer(self.n2(h))
        x = h + self.Wv(y)
        m = self.n4(x)
        return x + self.W2(F.silu(self.W1(m)))

    def init_state(self, B, device=None, dtype=None):
        """Streaming state for O(1) per-token generation (no ctx re-feeds)."""
        kw = {} if device is None else {"device": device}
        return {"buf": torch.zeros(B, self.conv.kernel_size[0] - 1, self.n1.w.shape[0],
                                   dtype=dtype or self.n1.w.dtype, **kw),
                "h": torch.zeros(B, self.n1.w.shape[0],
                                 dtype=dtype or self.n1.w.dtype, **kw)}

    def forward_step(self, x, st):
        """One token [B,D] + state -> (out [B,D], new state). Exact match of forward()."""
        if st is None:
            st = self.init_state(x.shape[0], device=x.device, dtype=x.dtype)
        xn = self.n1(x)
        w = torch.cat([st["buf"].to(x.dtype), xn.unsqueeze(1)], dim=1)
        c = F.conv1d(w.transpose(1, 2), self.conv.weight.to(x.dtype),
                     self.conv.bias.to(x.dtype) if self.conv.bias is not None else None,
                     groups=self.conv.groups)
        h = x + c.squeeze(-1) * 0.5
        hn = self.n2(h)
        f = torch.sigmoid(self.Wf(hn))
        i = torch.sigmoid(self.Wi(hn))
        z = torch.tanh(self.Wz(hn))
        o = self.Wo(hn)
        hh = f * st["h"].to(x.dtype) + i * z
        y = torch.sigmoid(o) * self.n3(hh)
        out = h + self.Wv(y)
        m = self.n4(out)
        out = out + self.W2(F.silu(self.W1(m)))
        return out, {"buf": w[:, 1:, :].detach(), "h": hh.detach()}


_ROPE_CACHE = {}
ROPE_MAX = 8192


def _rope_table(dh, need, device, dtype=None, base=10000.0):
    """Cached cos/sin rows [need, dh/2] in the COMPUTE dtype (bf16 on CUDA:
    fp32 table would upcast q/k and disable SDPA flash). Computed once per
    (dh, device, dtype) up to ROPE_MAX, sliced afterwards."""
    key = (dh, str(device), str(dtype or "f32"))
    hit = _ROPE_CACHE.get(key)
    if hit is None:
        inv = 1.0 / (base ** (torch.arange(0, dh, 2, device=device).float() / dh))
        pos = torch.arange(ROPE_MAX, device=device).float()
        ang = torch.outer(pos, inv)
        dt = torch.bfloat16 if str(dtype) == "torch.bfloat16" else torch.float32
        hit = (torch.cos(ang).to(dt), torch.sin(ang).to(dt))
        if len(_ROPE_CACHE) < 16:
            _ROPE_CACHE[key] = hit
    return hit[0][:need], hit[1][:need]


def _rope_apply(x, cos, sin):
    """x: [..., T, dh]. Rotary position embedding (absolute positions)."""
    x1, x2 = x.chunk(2, dim=-1)
    c = cos.view(*([1] * (x.dim() - 2)), -1, x1.shape[-1])
    s = sin.view(*([1] * (x.dim() - 2)), -1, x1.shape[-1])
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)


try:
    from torch.nn.attention.flex_attention import flex_attention as _flex_attn
    from torch.nn.attention.flex_attention import create_block_mask as _block_mask

    _HAS_FLEX = True
except Exception:
    _flex_attn = None
    _block_mask = None
    _HAS_FLEX = False

try:
    from torch._higher_order_ops import associative_scan as _assoc_scan

    # NOTE: eager autograd through associative_scan allocates ~10GB in
    # backward (verified) - only safe under inductor, which fuses it.
    # The plain loop below compiles equally well, so assoc stays OFF until
    # a compiled-backward memory win is proven. See round-1 review.
    _HAS_ASSOC = False
except Exception:
    _assoc_scan = None
    _HAS_ASSOC = False


def _scan_combine(a, b):
    """Hillis-Steele combine for (A, Bc) pairs: exact same math as the loop."""
    Aa, Ba = a
    Ab, Bb = b
    return (Ab * Aa, Ab * Ba + Bb)


_BM_CACHE = {}


class SlidingWindowAttn(nn.Module):
    """Causal sliding-window self-attention (hybrid recall layer for PGLR).

    Bounded KV (<= window) -> O(1) memory/token like the recurrence, but with
    exact associative recall inside the window (the known weak spot of pure SSMs).
    RoPE gives queries/keys absolute distance info (order + how far), which a
    bare causal mask cannot express.
    """

    def __init__(self, d, heads=8, window=256):
        super().__init__()
        assert d % heads == 0
        self.heads, self.dh, self.window = heads, d // heads, window
        self.Wqkv = nn.Linear(d, 3 * d, bias=False)
        self.Wo = nn.Linear(d, d, bias=False)
        nn.init.normal_(self.Wqkv.weight, std=0.02)
        nn.init.normal_(self.Wo.weight, std=0.02)

    def forward(self, x):
        B, T, D = x.shape
        qkv = self.Wqkv(x).view(B, T, 3, self.heads, self.dh).transpose(1, 3)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        cos, sin = _rope_table(self.dh, T, x.device, q.dtype)
        q, k = _rope_apply(q, cos, sin), _rope_apply(k, cos, sin)
        if _HAS_FLEX and x.is_cuda:
            win = self.window
            key = (B, self.heads, T, x.device)
            bm = _BM_CACHE.get(key)
            if bm is None:
                def _win_mask(b, h, q_idx, kv_idx):
                    return (q_idx >= kv_idx) & (q_idx - kv_idx < win)

                bm = _block_mask(_win_mask, B, self.heads, T, T, device=x.device)
                if len(_BM_CACHE) < 8:
                    _BM_CACHE[key] = bm
            y = _flex_attn(q, k, v, block_mask=bm)
        else:
            i = torch.arange(T, device=x.device)
            mask = (i.view(1, 1, T, 1) >= i.view(1, 1, 1, T)) & \
                   (i.view(1, 1, T, 1) - i.view(1, 1, 1, T) < self.window)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.Wo(y.transpose(1, 2).reshape(B, T, D))

    def forward_step(self, x, st):
        """One token [B,D] + KV cache (capped at window) -> (out, new cache).

        Keys are rotated at insert with their absolute position, so the
        trimmed cache stays valid without recompute."""
        B, D = x.shape
        q, k, v = self.Wqkv(x).view(B, 3, self.heads, self.dh).unbind(dim=1)
        q, k = q.unsqueeze(2), k.unsqueeze(2)  # [B,H,1,Dh]
        v = v.unsqueeze(2)
        pos = 0 if st is None or not isinstance(st, dict) else st.get("pos", 0)
        cos, sin = _rope_table(self.dh, pos + 1, x.device, q.dtype)
        q = _rope_apply(q, cos[pos:pos + 1].unsqueeze(0), sin[pos:pos + 1].unsqueeze(0))
        k = _rope_apply(k, cos[pos:pos + 1].unsqueeze(0), sin[pos:pos + 1].unsqueeze(0))
        if st is None or "k" not in st:
            st = {"k": k, "v": v, "pos": pos + 1}
        else:
            st = {"k": torch.cat([st["k"], k], dim=2)[:, :, -self.window:].detach(),
                  "v": torch.cat([st["v"], v], dim=2)[:, :, -self.window:].detach(),
                  "pos": pos + 1}
        y = F.scaled_dot_product_attention(q, st["k"], st["v"])
        return self.Wo(y.transpose(1, 2).reshape(B, D)), st


class HybridBlock(ProcBlock):
    """PGLR block with the recurrence swapped for sliding-window attention."""

    def __init__(self, d, mlp, k=4, heads=8, window=256):
        super().__init__(d, mlp, k, pglr=False)
        self.attn = SlidingWindowAttn(d, heads, window)

    def mixer(self, hn):
        return self.attn(hn)

    def forward_step(self, x, st):
        if st is None:
            st = {"conv": torch.zeros(x.shape[0], self.conv.kernel_size[0] - 1, x.shape[1],
                                      device=x.device, dtype=x.dtype),
                  "kv": None, "h": None}
        xn = self.n1(x)
        w = torch.cat([st["conv"].to(x.dtype), xn.unsqueeze(1)], dim=1)
        c = F.conv1d(w.transpose(1, 2), self.conv.weight.to(x.dtype),
                     self.conv.bias.to(x.dtype) if self.conv.bias is not None else None,
                     groups=self.conv.groups)
        h = x + c.squeeze(-1) * 0.5
        y, kv = self.attn.forward_step(self.n2(h), st["kv"])
        out = h + self.Wv(y)
        m = self.n4(out)
        out = out + self.W2(F.silu(self.W1(m)))
        return out, {"conv": w[:, 1:, :].detach(), "kv": kv, "h": None}


class ProcLM(nn.Module):
    def __init__(self, vocab, d=512, layers=8, mlp=None, k=4, tie=False,
                 ckpt_blocks=False):
        super().__init__()
        self.tie = tie
        self.ckpt_blocks = ckpt_blocks  # activation checkpointing per block:
        # recompute (not store) block activations in backward. Trades ~+30%
        # step time for ~-50% activation memory. OOM guard, default off.
        self.E = nn.Embedding(vocab, d)
        nn.init.normal_(self.E.weight, std=0.05)
        self.blocks = nn.ModuleList([ProcBlock(d, mlp or 4 * d, k) for _ in range(layers)])
        self.nout = RMSNorm(d)
        if tie:
            self.U = None  # output projection shares E.weight (saves vocab*d params)
        else:
            self.U = nn.Linear(d, vocab, bias=False)
            nn.init.normal_(self.U.weight, std=0.02)

    def unembed(self, x):
        if self.U is None:
            return F.linear(x, self.E.weight)
        return self.U(x)

    def forward(self, ids):
        x = self.E(ids)
        if self.ckpt_blocks:
            from torch.utils.checkpoint import checkpoint
            for b in self.blocks:
                x = checkpoint(b, x, use_reentrant=False)
        else:
            for b in self.blocks:
                x = b(x)
        return self.unembed(self.nout(x))

    def init_mtp(self, extra, style="split"):
        """Pre-create MTP adapter heads (call BEFORE building optimizers).
        style="split": per-head Linear(d, d) + shared unembedding.
        style="tied": no new params (interference risk, kept for ablation)."""
        import torch.nn as nn
        self.mtp_extra = extra
        self.mtp_style = style
        if style == "split" and extra > 0:
            d = self.E.embedding_dim
            self.mtp_adapters = nn.ModuleList(
                [nn.Linear(d, d, bias=False) for _ in range(extra)])
            for lin in self.mtp_adapters:
                nn.init.normal_(lin.weight, std=0.02)
        else:
            self.mtp_adapters = None
        return self

    def forward_mtp(self, ids, extra=None, style=None):
        """Multi-token prediction heads. See init_mtp. Returns
        [out_0..out_extra]; train: loss = CE_0 + 0.5*CE_1 + 0.25*CE_2 ..."""
        extra = getattr(self, "mtp_extra", 0) if extra is None else extra
        if style is None:
            style = getattr(self, "mtp_style", "tied")
        x = self.E(ids)
        for b in self.blocks:
            x = b(x)
        h = self.nout(x)
        L = h.shape[1]
        outs = [self.unembed(h)]
        for k in range(1, (extra or 0) + 1):
            hk = h[:, :L - k]
            if style == "split" and getattr(self, "mtp_adapters", None) is not None:
                hk = self.mtp_adapters[k - 1](hk)
            outs.append(self.unembed(hk))
        return outs

    def forward_step(self, ids, states):
        """Streaming: ids [B] token ids, states list per block (or None).
        Returns (logits [B,vocab], new states). Exact match of forward()."""
        x = self.E(ids)
        new_states = []
        for b, st in zip(self.blocks, states if states is not None else [None] * len(self.blocks)):
            x, st2 = b.forward_step(x, st)
            new_states.append(st2)
        return self.unembed(self.nout(x)), new_states

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


class ProcLMv2(ProcLM):
    """Hybrid PGLR + sliding-window attention (recall layers).

    attn_at: 0-based block positions using HybridBlock (rest are ProcBlock).
    Fresh checkpoint lineage (cfg includes attn map) - warm-start by surgery:
    copy E/blocks/nout/U from a v1 ckpt, leave new attn layers random.
    """

    def __init__(self, vocab, d=512, layers=12, mlp=None, k=4,
                 attn_at=(4, 9), heads=8, window=256, tie=False,
                 ckpt_blocks=False):
        nn.Module.__init__(self)
        self.cfg_extra = {"attn_at": tuple(attn_at), "heads": heads,
                          "window": window, "tie": tie}
        self.tie = tie
        self.ckpt_blocks = ckpt_blocks
        self.E = nn.Embedding(vocab, d)
        nn.init.normal_(self.E.weight, std=0.05)
        self.blocks = nn.ModuleList([
            HybridBlock(d, mlp or 4 * d, k, heads, window) if i in set(attn_at)
            else ProcBlock(d, mlp or 4 * d, k)
            for i in range(layers)])
        self.nout = RMSNorm(d)
        if tie:
            self.U = None
        else:
            self.U = nn.Linear(d, vocab, bias=False)
            nn.init.normal_(self.U.weight, std=0.02)

    # forward_step inherited from ProcLM (exact streaming for both block types)


def model_device(model):
    """Device of model parameters (train on cuda, chat on cpu - shared code)."""
    return next(model.parameters()).device


def cosine_lr(step, total, base, floor=0.1):
    return base * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * step / total)))


def cfg_key(cfg):
    """Normalized arch identity for resume compat checks. Accepts legacy
    3-tuples (vocab, d, layers) and new 4-tuples (vocab, d, layers, opts)."""
    if len(cfg) == 3:
        vocab, d, layers = cfg
        return (vocab, d, layers, False, False)
    vocab, d, layers, opts = cfg
    return (vocab, d, layers, bool(opts.get("hybrid")), bool(opts.get("tie")))


def model_from_ckpt(ckpt_path, map_location="cpu"):
    """Build the right model class from ckpt cfg and load weights.

    Tolerates exactly one upgrade gap: missing Wf/Wi biases (forget-bias
    arch change). Anything else missing/unexpected raises.
    Returns (model.eval(), ckpt_dict).
    """
    ck = torch.load(ckpt_path, map_location=map_location, weights_only=False)
    cfg = ck.get("cfg", (8000, 512, 8))
    if len(cfg) == 3:
        vocab, d, layers = cfg
        model = ProcLM(vocab, d=d, layers=layers)
    else:
        vocab, d, layers, opts = cfg
        kw = dict(tie=opts.get("tie", False))
        if opts.get("hybrid"):
            model = ProcLMv2(vocab, d=d, layers=layers,
                             attn_at=tuple(opts.get("attn_at", (4, 9))),
                             heads=opts.get("heads", 8),
                             window=opts.get("window", 256), **kw)
        else:
            model = ProcLM(vocab, d=d, layers=layers, **kw)
    own, have = set(model.state_dict()), set(ck["sd"])
    missing, unexpected = own - have, have - own
    allowed = {k for k in missing if k.endswith((".Wf.bias", ".Wi.bias"))}
    if (missing - allowed) or unexpected:
        raise RuntimeError(
            f"ckpt/model mismatch: missing={sorted(missing - allowed)[:5]} "
            f"unexpected={sorted(unexpected)[:5]}")
    if allowed:
        print(f"note: {len(allowed)} new gate biases start fresh (forget-bias upgrade)")
    model.load_state_dict(ck["sd"], strict=False)
    return model.eval(), ck


def surgery_v1_to_v2(v1_ckpt_path, attn_at=(4, 9), heads=8, window=256, tie=False,
                     out_path=None):
    """Warm-start a v2 (hybrid) checkpoint from a trained v1 ckpt.

    Copies E, all PGLR blocks at shared positions (weights only - new gate
    biases keep fresh forget-bias init), nout, U. Attention layers stay
    random. Optimizer is NOT carried over (fresh start).
    """
    ck = torch.load(v1_ckpt_path, map_location="cpu", weights_only=False)
    vocab, d, layers = ck["cfg"][:3]
    model = ProcLMv2(vocab, d=d, layers=layers, attn_at=attn_at,
                     heads=heads, window=window, tie=tie)
    src, dst = ck["sd"], model.state_dict()
    copied = 0
    for k, v in src.items():
        if k in dst and dst[k].shape == v.shape:
            dst[k] = v
            copied += 1
    model.load_state_dict(dst)
    new_ck = {"sd": dst,
              "opt": None, "muon": None, "optim": ck.get("optim", "adamw"),
              "cfg": (vocab, d, layers, {"hybrid": True, "attn_at": tuple(attn_at),
                                         "heads": heads, "window": window, "tie": tie}),
              "step": int(ck.get("step", 0)),
              "surgery_from": v1_ckpt_path}
    if out_path:
        torch.save(new_ck, out_path)
    print(f"surgery: copied {copied} tensors from {v1_ckpt_path} (step {new_ck['step']})")
    return new_ck
