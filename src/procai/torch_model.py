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
    def __init__(self, d, mlp, k=4):
        super().__init__()
        self.n1, self.n2, self.n3, self.n4 = (RMSNorm(d) for _ in range(4))
        self.conv = nn.Conv1d(d, d, k, groups=d, padding=k - 1)
        for m in (self.n1, self.n2, self.n3, self.n4):
            nn.init.ones_(m.w)
        self.Wf = nn.Linear(d, d, bias=False)
        self.Wi = nn.Linear(d, d, bias=False)
        self.Wz = nn.Linear(d, d, bias=False)
        self.Wo = nn.Linear(d, d, bias=False)
        self.Wv = nn.Linear(d, d, bias=False)
        self.W1 = nn.Linear(d, mlp, bias=False)
        self.W2 = nn.Linear(mlp, d, bias=False)
        for lin in (self.Wf, self.Wi, self.Wz, self.Wo, self.Wv, self.W1, self.W2):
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


class SlidingWindowAttn(nn.Module):
    """Causal sliding-window self-attention (hybrid recall layer for PGLR).

    Bounded KV (<= window) -> O(1) memory/token like the recurrence, but with
    exact associative recall inside the window (the known weak spot of pure SSMs).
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
        i = torch.arange(T, device=x.device)
        mask = (i.view(1, 1, T, 1) >= i.view(1, 1, 1, T)) & \
               (i.view(1, 1, T, 1) - i.view(1, 1, 1, T) < self.window)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.Wo(y.transpose(1, 2).reshape(B, T, D))

    def forward_step(self, x, st):
        """One token [B,D] + KV cache (capped at window) -> (out, new cache)."""
        B, D = x.shape
        q, k, v = self.Wqkv(x).view(B, 3, self.heads, self.dh).unbind(dim=1)
        q, k, v = (t.unsqueeze(2) for t in (q, k, v))  # [B,H,1,Dh]
        if "k" not in (st if isinstance(st, dict) else {}):
            st = {"k": k, "v": v}
        else:
            st = {"k": torch.cat([st["k"], k], dim=2)[:, :, -self.window:].detach(),
                  "v": torch.cat([st["v"], v], dim=2)[:, :, -self.window:].detach()}
        y = F.scaled_dot_product_attention(q, st["k"], st["v"])
        return self.Wo(y.transpose(1, 2).reshape(B, D)), st


class HybridBlock(ProcBlock):
    """PGLR block with the recurrence swapped for sliding-window attention."""

    def __init__(self, d, mlp, k=4, heads=8, window=256):
        super().__init__(d, mlp, k)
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
    def __init__(self, vocab, d=512, layers=8, mlp=None, k=4):
        super().__init__()
        self.E = nn.Embedding(vocab, d)
        nn.init.normal_(self.E.weight, std=0.05)
        self.blocks = nn.ModuleList([ProcBlock(d, mlp or 4 * d, k) for _ in range(layers)])
        self.nout = RMSNorm(d)
        self.U = nn.Linear(d, vocab, bias=False)
        nn.init.normal_(self.U.weight, std=0.02)

    def forward(self, ids):
        x = self.E(ids)
        for b in self.blocks:
            x = b(x)
        return self.U(self.nout(x))

    def forward_step(self, ids, states):
        """Streaming: ids [B] token ids, states list per block (or None).
        Returns (logits [B,vocab], new states). Exact match of forward()."""
        x = self.E(ids)
        new_states = []
        for b, st in zip(self.blocks, states if states is not None else [None] * len(self.blocks)):
            x, st2 = b.forward_step(x, st)
            new_states.append(st2)
        return self.U(self.nout(x)), new_states

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


class ProcLMv2(ProcLM):
    """Hybrid PGLR + sliding-window attention (recall layers).

    attn_at: 0-based block positions using HybridBlock (rest are ProcBlock).
    Fresh checkpoint lineage (cfg includes attn map) - warm-start by surgery:
    copy E/blocks/nout/U from a v1 ckpt, leave new attn layers random.
    """

    def __init__(self, vocab, d=512, layers=12, mlp=None, k=4,
                 attn_at=(4, 9), heads=8, window=256):
        nn.Module.__init__(self)
        self.cfg_extra = {"attn_at": tuple(attn_at), "heads": heads, "window": window}
        self.E = nn.Embedding(vocab, d)
        nn.init.normal_(self.E.weight, std=0.05)
        self.blocks = nn.ModuleList([
            HybridBlock(d, mlp or 4 * d, k, heads, window) if i in set(attn_at)
            else ProcBlock(d, mlp or 4 * d, k)
            for i in range(layers)])
        self.nout = RMSNorm(d)
        self.U = nn.Linear(d, vocab, bias=False)
        nn.init.normal_(self.U.weight, std=0.02)

    # forward_step inherited from ProcLM (exact streaming for both block types)


def cosine_lr(step, total, base, floor=0.1):
    return base * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * step / total)))
