"""PGLR (parallel gated linear recurrence) language model in PyTorch.

Trains on CUDA (bf16 mixed), runs anywhere: the single-token decode path is
memory-bandwidth bound and is tuned for the CPU.
Recurrence is a parallel associative scan over T (log2(T) vectorized rounds);
all heavy lifting is big matmuls.

Three ways to run the same weights, all numerically the same state math
(verified in scripts/longctx_check.py):
  forward(ids)            whole sequence at once - the training path
  forward_step(ids, st)   one token, O(1) state, ~60 tok/s CPU
  prefill(ids, st)        chunked PARALLEL, state carried across chunks -
                          the prompt feeder, ~22k tok/s fp32 on one GPU
"""
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from procai.w8a16_cuda import w8a16_linear  # fused W8A16 GEMM (import-safe: torch-only, kernel builds lazily)


class RMSNorm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))

    def forward(self, x):
        # F.rms_norm is the fused kernel: same math, bit-identical output
        # (verified), 6 ops -> 1. There are 4 norms per block and 64 per
        # token, and a single-token decode step is ~3700 aten calls, so the
        # op count is the second cost after the weight reads.
        return F.rms_norm(x, self.w.shape, self.w, 1e-6)


def scan_recurrence(f, i, z, h0=None, force=None, C=64):
    """Parallel associative scan for h_t = f_t*h_{t-1} + i_t*z_t (h_{-1}=0).

    Two-level Hillis-Steele: log2(C) vectorized rounds inside each C-chunk
    (batched over chunks), then a cheap sequential carry over the n chunk
    totals. Same math as the sequential T-loop (forward maxdiff 4.8e-07,
    grads ~2e-06 vs the old full-width loop) at a fraction of the work:
    forward ~2-3x, backward ~10x on CPU (the old loop's backward
    materialized the whole round graph). f,i,z: [B,T,D] -> H [B,T,D].
    Out-of-place (autograd-safe); padding uses the identity elements
    (f=1, Bc=0) so ragged T needs no special case.
    h0: optional incoming state [B,D] (h_{-1} := h0 instead of 0). This is what
    lets a chunk of a long prompt be scanned in parallel while continuing from
    the state the previous chunk left behind.
    force: optional additive forcing [B,T,D] on Bc (CPF: previous pass's H
    trajectory scaled by sigmoid(carry)). None (default) is the base path.
    """
    if f.shape[1] == 0:
        raise ValueError("scan_recurrence: empty sequence (T=0)")
    B, T, D = f.shape
    Bc = i * z
    if force is not None:
        Bc = Bc + force.to(dtype=Bc.dtype, device=Bc.device)
    n = (T + C - 1) // C
    pad = n * C - T
    if pad:
        f = torch.cat([f, torch.ones(B, pad, D, dtype=f.dtype, device=f.device)], 1)
        Bc = torch.cat([Bc, torch.zeros(B, pad, D, dtype=Bc.dtype, device=Bc.device)], 1)
    A = f.view(B, n, C, D)
    Bb = Bc.view(B, n, C, D)
    s = 1
    while s < C:  # Hillis-Steele inside each chunk, batched over chunks
        a_new = torch.cat([A[:, :, :s], A[:, :, s:] * A[:, :, :-s]], 2)
        Bb = torch.cat([Bb[:, :, :s], A[:, :, s:] * Bb[:, :, :-s] + Bb[:, :, s:]], 2)
        A = a_new
        s *= 2
    a_tot, b_tot = A[:, :, -1], Bb[:, :, -1]  # [B,n,D] chunk affine totals
    if h0 is None:
        h = torch.zeros(B, D, dtype=Bc.dtype, device=Bc.device)
    else:  # defensive cast: under autocast the carried h may be fp32 vs bf16 Bc
        h = h0.reshape(B, D).to(dtype=Bc.dtype, device=Bc.device)
    hin = []
    for c in range(n):  # sequential over chunk totals only (n = T/C)
        hin.append(h)
        h = a_tot[:, c] * h + b_tot[:, c]
    hin = torch.stack(hin, 1)  # [B,n,D]
    H = Bb + A * hin[:, :, None, :]
    return H.reshape(B, n * C, D)[:, :T]


def _fused_gates_apply(block, hn):
    """hn [...,d] -> [...,4d] through the fused gates (fp or W8A16).

    fp blocks: F.linear on the (W, b) pair (unchanged path). Quantized
    blocks (_fused_is_q, set by ensure_fused): the fused (q, scales, bias)
    triple through the W8A16 kernel (M<=8) or the dequant path (prefill
    rows). Eager calls run ensure_fused() first (cheap cache hit after the
    first build) so the very first touch discovers fp-vs-quantized; under
    dynamo both read precomputed attrs (no data_ptr tracing).
    """
    if torch.compiler.is_compiling():
        if block._fused_is_q:
            try:
                q, s, b = block._fWq, block._fWs, block._fbb
            except AttributeError:
                raise RuntimeError(
                    "fused W8A16 gates not warmed: call ensure_fused() on all "
                    "PGLR blocks before compiling/capturing the static step")
            return w8a16_linear(hn, q, s, b)
        W, b = block._fused_gates()
        return F.linear(hn, W, b)
    block.ensure_fused()
    if block._fused_is_q:
        return w8a16_linear(hn, block._fWq, block._fWs, block._fbb)
    return F.linear(hn, block._fW, block._fb)


class ProcBlock(nn.Module):
    FORGET_BIAS = 2.0  # sigmoid(2) ~= 0.88: fresh memory half-life ~5 tokens,
    # not ~1 (sigmoid(0) = 0.5). Same lesson as LSTM forget-bias = 1.0.
    _fused_is_q = False  # class default; ensure_fused sets the instance flag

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
            # PVG (S1): significance-conditioned gate biases. Zero-init = invisible
            # until trained; inactive unless pvg=(ids, table) is passed to mixer.
            self.pvg_Uf = nn.Linear(32, d, bias=False)
            self.pvg_Ui = nn.Linear(32, d, bias=False)
            nn.init.zeros_(self.pvg_Uf.weight)
            nn.init.zeros_(self.pvg_Ui.weight)
            # B1: significance-synchronized forget-gate reset, f *= (1-h*b).
            # One scalar per block (sigmoid hardness, init soft ~0.12); b comes
            # from the harness (1 on the first token of a new column/number).
            self.b1_hard = nn.Parameter(torch.tensor(-2.0))
        self.Wv = nn.Linear(d, d, bias=False)
        self.W1 = nn.Linear(d, mlp, bias=False)
        self.W2 = nn.Linear(mlp, d, bias=False)
        self._fused_cache = None  # (key, W[4d,d], b[4d]) for _fused_gates
        for lin in (self.Wv, self.W1, self.W2):
            nn.init.normal_(lin.weight, std=0.02)
        nn.init.normal_(self.conv.weight, std=0.05)
        nn.init.zeros_(self.conv.bias)

    def mixer(self, hn, st=None, gate_bias=None, forcing=None, return_H=False, pvg=None,
              a1=None, b1=None):
        """Sequence mixer -> (y [B,T,D], h [B,D] last). Override in HybridBlock.

        st: incoming streaming state; only the recurrence state h is read, so a
        chunk of a long prompt continues from where the previous chunk stopped.
        gate_bias: optional (bf [D], bi [D]) added to the Wf/Wi pre-activations
        (T-Ladder: pass-conditioned timescale biases, shared across looped
        blocks). None is the base path, bit-identical.
        forcing: optional (F [B,T,D], carry [D]); the scan's Bc gains
        sigmoid(carry)*F (CPF: previous pass's H trajectory). None is base.
        return_H: also return the full H trajectory [B,T,D] (CPF needs the
        pass-0 trajectories to force pass 1).
        pvg: optional (ids [...], table [16,32]); significance-conditioned gate
        biases Uf/Ui(table[ids]) added to Wf/Wi pre-activations (S1 Place-Value
        Gating). ids=16 (EMPTY) masks to zero. None is the base path.
        """
        assert self.pglr, "ProcBlock(pglr=False) must override mixer (see HybridBlock)"
        if gate_bias is None:
            pf, pi = self.Wf(hn), self.Wi(hn)
        else:
            pf = self.Wf(hn) + gate_bias[0]
            pi = self.Wi(hn) + gate_bias[1]
        if pvg is not None:
            ids, table = pvg
            e = table[ids.clamp(0, 15)]
            m = (ids != 16).to(dtype=hn.dtype).unsqueeze(-1)
            pf = pf + self.pvg_Uf(e) * m
            pi = pi + self.pvg_Ui(e) * m
        f, i = torch.sigmoid(pf), torch.sigmoid(pi)
        if b1 is not None:  # B1: column-boundary forget reset (PGLR-only)
            hard = torch.sigmoid(self.b1_hard) * b1.to(dtype=f.dtype).unsqueeze(-1)
            f = f * (1.0 - hard)
        z = torch.tanh(self.Wz(hn))
        o = self.Wo(hn)
        h0 = None if st is None else st.get("h")
        if forcing is None:
            H = scan_recurrence(f, i, z, h0)
        else:
            Fb, carry = forcing
            H = scan_recurrence(f, i, z, h0,
                                force=torch.sigmoid(carry) * Fb)
        y = torch.sigmoid(o) * self.n3(H)
        return (y, H[:, -1], H) if return_H else (y, H[:, -1])

    def forward(self, x, gate_bias=None, forcing=None, return_H=False, pvg=None, a1=None,
              b1=None):
        B, T, D = x.shape
        h = x + self.conv(self.n1(x).transpose(1, 2))[:, :, :T].transpose(1, 2) * 0.5
        if return_H:
            y, _, H = self.mixer(self.n2(h), None, gate_bias, forcing, return_H=True,
                                 pvg=pvg, a1=a1, b1=b1)
        else:
            y, _ = self.mixer(self.n2(h), None, gate_bias, forcing, pvg=pvg, a1=a1, b1=b1)
            H = None
        x = h + self.Wv(y)
        m = self.n4(x)
        out = x + self.W2(F.silu(self.W1(m)))
        return (out, H) if return_H else out

    def depth_loop(self, x, H_frozen, h0=None, K=2):
        """R1 depth loop: iterate the channel MLP K times on a FROZEN scan.

        The horizontal recurrence has already run exactly ONCE for this
        sequence: H_frozen is its full H trajectory [B,T,D] and is read-only
        here (R1 - the loop NEVER re-scans, so heavy and light tokens cannot
        forget at different rates). Each iteration re-applies the shared
        position-wise channel MLP and re-adds h0 (R2 input injection: without
        it a shared-weight loop collapses to a fixed point or drifts
        off-distribution within a few iterations).

        x: block input [B,T,D]. h0: injection anchor [B,T,D]; None -> the
        block's post-mixer activation (the MLP sub-layer's input h_t^(0)).
        K=1 with h0=None is bit-identical to forward() (same ops, same order;
        asserted in scripts/r1_tiny.py). Zero new params: pure weight reuse.
        """
        assert K >= 1, f"depth iterations must be >= 1, got {K}"
        T = x.shape[1]
        h = x + self.conv(self.n1(x).transpose(1, 2))[:, :, :T].transpose(1, 2) * 0.5
        y = torch.sigmoid(self.Wo(self.n2(h))) * self.n3(H_frozen)
        u = h + self.Wv(y)
        if h0 is None:
            h0 = u
        for _ in range(K):
            u = h0 + self.W2(F.silu(self.W1(self.n4(u))))
        return u

    def init_state(self, B, device=None, dtype=None):
        """Streaming state for O(1) per-token generation (no ctx re-feeds)."""
        kw = {} if device is None else {"device": device}
        return {"conv": torch.zeros(B, self.conv.kernel_size[0] - 1, self.n1.w.shape[0],
                                    dtype=dtype or self.n1.w.dtype, **kw),
                "h": torch.zeros(B, self.n1.w.shape[0],
                                 dtype=dtype or self.n1.w.dtype, **kw)}

    def init_static_state(self, B, device=None, dtype=None):
        """Fixed-address state for the compiled/graph decode path (built ONCE).

        Same tensors as init_state; the difference is the contract, not the
        content: forward_step_static mutates these buffers in place and never
        reallocates, so every address the graph touches stays valid across
        replay. See ProcLM.forward_step_static."""
        kw = {} if device is None else {"device": device}
        dt = dtype or self.n1.w.dtype
        return {"conv": torch.zeros(B, self.conv.kernel_size[0] - 1,
                                    self.n1.w.shape[0], dtype=dt, **kw),
                "h": torch.zeros(B, self.n1.w.shape[0], dtype=dt, **kw)}

    def _fused_gates(self):
        """Fused [Wf,Wi,Wz,Wo] inference GEMM: 1 launch instead of 4.

        Returns (W [4d,d], b [4d]). Under dynamo/inductor returns the
        precomputed pair (attribute reads trace as graph inputs; the lazy
        key uses data_ptr, which dynamo cannot trace). ensure_fused()
        refreshes it - every compile/capture warmup calls it, so traced
        code always sees fresh weights. PGLR blocks only. Numerics:
        bit-exact (0.0 unit diff). fp weights only - quantized blocks go
        through _fused_gates_apply (this raises loudly if called on one)."""
        if torch.compiler.is_compiling():
            try:
                return self._fW, self._fb
            except AttributeError:
                raise RuntimeError(
                    "fused gates not warmed: call ensure_fused() on all "
                    "PGLR blocks before compiling/capturing the static step")
        out = self.ensure_fused()
        if self._fused_is_q:
            raise RuntimeError("_fused_gates is fp-only; quantized blocks must "
                               "use _fused_gates_apply")
        return out

    def ensure_fused(self):
        """(Re)build the fused gate pair if any source weight changed.

        W8A16 models (see apply_dtype "w8a16") take the quantized branch:
        builds the fused (q, scales, bias) triple instead and sets
        _fused_is_q; _fused_gates_apply routes those through the kernel."""
        f, i, z, o = self.Wf, self.Wi, self.Wz, self.Wo
        from procai.w8a16_cuda import W8A16Linear
        nq = sum(isinstance(l, W8A16Linear) for l in (f, i, z, o))
        if nq:
            if nq != 4:
                raise RuntimeError(
                    f"mixed fp/quantized gate linears ({nq}/4) - refusing to "
                    f"fuse silently; quantize all four or none")
            return self.ensure_fused_q()
        self._fused_is_q = False
        key = (f.weight.data_ptr(), i.weight.data_ptr(),
               z.weight.data_ptr(), o.weight.data_ptr(),
               f.weight._version + i.weight._version + z.weight._version +
               o.weight._version, str(f.weight.dtype), str(f.weight.device))
        hit = self._fused_cache
        if hit is not None and hit[0] == key:
            self._fW, self._fb = hit[1], hit[2]
            return hit[1], hit[2]
        with torch.no_grad():
            W = torch.cat([f.weight.detach(), i.weight.detach(),
                           z.weight.detach(), o.weight.detach()], dim=0)
            d = f.weight.shape[0]
            zb = torch.zeros(d, dtype=f.weight.dtype, device=f.weight.device)
            b = torch.cat([(f.bias.detach() if f.bias is not None else zb),
                           (i.bias.detach() if i.bias is not None else zb),
                           (z.bias.detach() if getattr(z, "bias", None) is not None else zb),
                           (o.bias.detach() if getattr(o, "bias", None) is not None else zb)])
        self._fused_cache = (key, W, b)
        self._fW, self._fb = W, b
        return W, b

    def ensure_fused_q(self):
        """(Re)build the fused W8A16 gate triple if any source changed.

        Returns (q [4d,d] int8, scales [4d,d//64] bf16, bias [4d] fp32),
        cached on the same _fused_cache slot (keyed on int8 storage, so an
        fp cache entry never collides). Under dynamo the triple is read
        from _fWq/_fWs/_fbb (see _fused_gates_apply) - every compile/capture
        warmup calls ensure_fused(), which lands here for quantized blocks.
        """
        f, i, z, o = self.Wf, self.Wi, self.Wz, self.Wo
        key = ("q8", f.qweight.data_ptr(), i.qweight.data_ptr(),
               z.qweight.data_ptr(), o.qweight.data_ptr(),
               f.scales.data_ptr(), i.scales.data_ptr(),
               z.scales.data_ptr(), o.scales.data_ptr(),
               str(f.qweight.device))
        hit = self._fused_cache
        if hit is not None and hit[0] == key:
            self._fWq, self._fWs, self._fbb = hit[1], hit[2], hit[3]
            self._fused_is_q = True
            return hit[1], hit[2], hit[3]
        with torch.no_grad():
            q = torch.cat([f.qweight, i.qweight, z.qweight, o.qweight], dim=0)
            s = torch.cat([f.scales, i.scales, z.scales, o.scales], dim=0)
            d = f.out_features
            zb = torch.zeros(d, dtype=torch.float32, device=q.device)
            b = torch.cat([(f.bias if f.bias is not None else zb),
                           (i.bias if i.bias is not None else zb),
                           (z.bias if z.bias is not None else zb),
                           (o.bias if o.bias is not None else zb)])
        self._fused_cache = (key, q, s, b)
        self._fWq, self._fWs, self._fbb = q, s, b
        self._fused_is_q = True
        return q, s, b

    def forward_step_static(self, x, st):
        """One token [B,D] on fixed-address state. Compiled-region body.

        Base architecture only (no gate_bias/pvg/b1 experiment hooks). Same
        math as forward_step: the manual k-tap dot is the same one the eager
        step uses, and st["h"]/st["conv"] are updated in place instead of
        reallocated. No `st is None` branch, no .to() casts (caller guarantees
        matching dtype/placement), no Python-int positions."""
        xn = self.n1(x)
        w = torch.cat([st["conv"], xn.unsqueeze(1)], dim=1)  # fixed [B,k,D], ephemeral
        Wt = self.conv.weight.squeeze(1).transpose(0, 1)     # [k,D], views (free)
        c = (w * Wt).sum(1)
        if self.conv.bias is not None:
            c = c + self.conv.bias
        h = x + c * 0.5
        hn = self.n2(h)
        pf, pi, pz, po = _fused_gates_apply(self, hn).split(hn.shape[-1], dim=-1)
        f, i = torch.sigmoid(pf), torch.sigmoid(pi)
        z = torch.tanh(pz)
        o = po
        hh = f * st["h"] + i * z
        st["h"].copy_(hh)  # in place: address fixed
        y = torch.sigmoid(o) * self.n3(st["h"])
        out = h + self.Wv(y)
        m = self.n4(out)
        out = out + self.W2(F.silu(self.W1(m)))
        st["conv"].copy_(w[:, 1:, :])  # in place: address fixed
        return out

    def forward_chunk(self, x, st=None, gate_bias=None, forcing=None):
        """Parallel prefill of T tokens [B,T,D] on top of state st -> (out [B,T,D], new state).

        Same math as T calls of forward_step - the conv buffer and the
        recurrence state carry over, nothing is re-fed - but the work is T rows
        wide instead of T tiny Python steps, so a long prompt is fed at GEMM
        speed. The whole chunk is always returned: the CALLER slices if it wants
        less, a block must not (returning only the last row would starve every
        block after it).
        """
        B, T, D = x.shape
        if st is None:
            st = self.init_state(B, device=x.device, dtype=x.dtype)
        xn = self.n1(x)
        kk = self.conv.kernel_size[0]
        # prepend the last kk-1 conv samples; the conv then needs no padding and
        # lands on exactly T outputs (identical to forward()'s zero-padded form)
        w = torch.cat([st["conv"].to(dtype=x.dtype, device=x.device), xn], dim=1)  # [B, kk-1+T, D]
        c = F.conv1d(w.transpose(1, 2), self.conv.weight.to(x.dtype),
                     self.conv.bias.to(x.dtype) if self.conv.bias is not None else None,
                     groups=self.conv.groups)  # [B, D, T]
        h = x + c.transpose(1, 2) * 0.5
        y, hh = self.mixer(self.n2(h), st, gate_bias, forcing)
        out = h + self.Wv(y)
        m = self.n4(out)
        out = out + self.W2(F.silu(self.W1(m)))
        keep = w[:, -(kk - 1):, :] if kk > 1 else w[:, 0:0, :]  # -0 == 0: k=1 keeps nothing
        new = {"conv": keep.detach(), "h": hh.detach()}
        return out, new

    def forward_chunk_static(self, x, st):
        """T-token chunk [B,T,D] on fixed-address state. In-place update.

        Base architecture only. Same math as T forward_step_static calls
        (scan carries h0 from st["h"]); used by speculative-verify graphs
        with small fixed T (K=2..4). All shapes static, no Python ints.
        """
        B, T, D = x.shape
        xn = self.n1(x)
        kk = self.conv.kernel_size[0]
        w = torch.cat([st["conv"], xn], dim=1)  # [B,kk-1+T,D], ephemeral
        c = F.conv1d(w.transpose(1, 2), self.conv.weight, self.conv.bias,
                     groups=self.conv.groups)
        h = x + c.transpose(1, 2) * 0.5
        hn = self.n2(h)
        Dd = hn.shape[-1]
        pf, pi, pz, po = _fused_gates_apply(self, hn).split(Dd, dim=-1)
        f, i = torch.sigmoid(pf), torch.sigmoid(pi)
        z = torch.tanh(pz)
        o = po
        H = scan_recurrence(f, i, z, st["h"])
        y = torch.sigmoid(o) * self.n3(H)
        out = h + self.Wv(y)
        m = self.n4(out)
        out = out + self.W2(F.silu(self.W1(m)))
        if kk > 1:
            st["conv"].copy_(w[:, -(kk - 1):, :])
        st["h"].copy_(H[:, -1])
        return out

    def forward_step(self, x, st, gate_bias=None, pvg=None, b1=None):
        """One token [B,D] + state -> (out [B,D], new state). Exact match of forward().

        gate_bias threads the T-Ladder pass bias through streaming. CPF forcing
        has no single-token form yet (TODO: needs the previous pass's H_t kept
        alongside the state); model-level looped streaming is still TODO as well.
        pvg: optional (ids [B], table) - S1 significance bias for this token.
        """
        if st is None:
            st = self.init_state(x.shape[0], device=x.device, dtype=x.dtype)
        xn = self.n1(x)
        w = torch.cat([st["conv"].to(dtype=x.dtype, device=x.device), xn.unsqueeze(1)], dim=1)
        # Manual k-tap depthwise dot (== the conv1d below it replaced): a single
        # output position needs no im2col machinery (measured 0.056 -> 0.031 ms
        # per block on CPU; float assoc differs at ~1e-7, inside the streaming
        # tolerance prefill already established at 3.3e-05).
        Wt = self.conv.weight.to(x.dtype).squeeze(1).transpose(0, 1)  # [k,D]
        c = (w * Wt).sum(1)
        if self.conv.bias is not None:
            c = c + self.conv.bias.to(x.dtype)
        h = x + c * 0.5
        hn = self.n2(h)
        pf, pi, pz, po = _fused_gates_apply(self, hn).split(hn.shape[-1], dim=-1)
        if gate_bias is not None:
            pf = pf + gate_bias[0]
            pi = pi + gate_bias[1]
        if pvg is not None:
            ids, table = pvg
            e = table[ids.clamp(0, 15)]
            m = (ids != 16).to(dtype=hn.dtype).unsqueeze(-1)
            pf = pf + self.pvg_Uf(e) * m
            pi = pi + self.pvg_Ui(e) * m
        f, i = torch.sigmoid(pf), torch.sigmoid(pi)
        if b1 is not None:  # B1: column-boundary forget reset (PGLR-only)
            hard = torch.sigmoid(self.b1_hard) * b1.to(dtype=f.dtype).unsqueeze(-1)
            f = f * (1.0 - hard)
        z = torch.tanh(pz)
        o = po
        hh = f * st["h"].to(dtype=x.dtype, device=x.device) + i * z
        y = torch.sigmoid(o) * self.n3(hh)
        out = h + self.Wv(y)
        m = self.n4(out)
        out = out + self.W2(F.silu(self.W1(m)))
        return out, {"conv": w[:, 1:, :].detach(), "h": hh.detach()}


_INV_CACHE = {}


def _rope_inv(dh, device, base=10000.0):
    """Cached 1/base^(2i/dh) frequencies, [dh/2], one buffer per (dh, device)."""
    key = (dh, str(device), base)
    inv = _INV_CACHE.get(key)
    if inv is None:
        # cached in fp64: every _rope_direct call needs double angles, and
        # .double() on each call reallocates. ("cuda" vs "cuda:0" may double
        # one tiny entry; harmless.)
        inv = 1.0 / (base ** (torch.arange(0, dh, 2, device=device).double() / dh))
        if len(_INV_CACHE) < 16:
            _INV_CACHE[key] = inv
    return inv


def _rope_direct(dh, pos, device=None, dtype=None, base=10000.0):
    """cos/sin for absolute position(s) pos, computed on the spot. No table.

    Replaces the cached ROPE_MAX=8192 table. That table did not fail loudly at
    the boundary: cos[pos:pos+1] came back EMPTY for pos >= 8192, cos.view
    (1,1,-1,dh/2) happily resolved to [1,1,0,dh/2], broadcasting collapsed the
    token axis to 0, and the decode died two lines later on the output reshape
    ("shape '[1, 64]' is invalid for input of size 0"). There is no ceiling
    now - a 1M-token prompt and a decode at pos 900k are both exact.

    Angles are built in float64 on purpose: at pos 1e6 a float32 angle already
    carries 1.4e-2 rad of error (fp32 has ~7 significant digits and pos spends
    7 of them), which shows up directly in the cos/sin of the low-order dims.
    pos: python int (-> [1, dh/2]) or 1-D tensor of positions (-> [len, dh/2]).

    Cost of the fp64 trig, measured: 85 us at T=1024/dh=80 on the 3070, 1.5 ms
    on the i7 - against 506 ms for a whole attention block forward, so under
    0.5% of any real step. Not worth a dtype branch to shave.
    """
    inv = _rope_inv(dh, device, base)  # already fp64 (cached)
    if torch.is_tensor(pos):
        ang = pos.reshape(-1, 1).to(inv.device).double() * inv
    else:
        ang = float(pos) * inv  # scalar * [dh/2], no host->device copy
    dt = dtype or torch.float32
    return ang.cos().to(dt), ang.sin().to(dt)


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

# NOTE: torch.associative_scan stays deliberately unused - eager autograd
# through it allocates ~10GB in backward (verified). The plain loop below
# compiles equally well. See scan_recurrence and the round-1 review notes.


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
        assert window >= 1, f"window must be >= 1, got {window}"
        assert (d // heads) % 2 == 0, f"dh={d // heads} must be even for RoPE halves"
        self.heads, self.dh, self.window = heads, d // heads, window
        self.Wqkv = nn.Linear(d, 3 * d, bias=False)
        self.Wo = nn.Linear(d, d, bias=False)
        nn.init.normal_(self.Wqkv.weight, std=0.02)
        nn.init.normal_(self.Wo.weight, std=0.02)

    def _qkv_rope(self, x, pos0=0, a1=None, pos_vec=None):
        """x [B,T,D] at absolute positions pos0..pos0+T-1 -> rotated q, k, raw v.

        [B,H,T,dh] each. One place computes the rotation, so the parallel
        forward, the parallel prefill and the one-token step cannot drift apart.
        a1: optional (bq, bk) [B,T,dh] pre-rope additive biases (S1-coupling:
        significance addressing, shared across heads).
        pos_vec: optional explicit [T] positions tensor (chunk-static path:
        arange() from a tensor bound is NOT capturable in CUDA graphs, so
        the caller builds positions with capturable elementwise ops).
        """
        B, T, D = x.shape
        qkv = self.Wqkv(x).view(B, T, 3, self.heads, self.dh).transpose(1, 3)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        if a1 is not None:
            q = q + a1[0].unsqueeze(1)
            k = k + a1[1].unsqueeze(1)
        if pos_vec is None:
            if T == 1 and not torch.is_tensor(pos0):
                p = pos0
            elif T == 1:
                # Tensor pos used AS-IS: arange(tensor, tensor+1) would extract a
                # Python int (aten::_local_scalar_dense, graph-hostile). Same
                # angles as the arange path - _rope_direct already takes tensors.
                p = pos0.reshape(1)
            else:
                p = torch.arange(pos0, pos0 + T, device=x.device)
        else:
            p = pos_vec
        cos, sin = _rope_direct(self.dh, p, x.device, q.dtype)
        return _rope_apply(q, cos, sin), _rope_apply(k, cos, sin), v

    def forward(self, x, a1=None):
        B, T, D = x.shape
        q, k, v = self._qkv_rope(x, 0, a1)
        if _HAS_FLEX and x.is_cuda:
            win = self.window
            key = (win, B, self.heads, T, x.device)
            bm = _BM_CACHE.get(key)
            if bm is None:
                def _win_mask(b, h, q_idx, kv_idx):
                    return (q_idx >= kv_idx) & (q_idx - kv_idx < win)

                bm = _block_mask(_win_mask, B, self.heads, T, T, device=x.device)
                if len(_BM_CACHE) >= 8:
                    _BM_CACHE.pop(next(iter(_BM_CACHE)))  # evict oldest: bounded cache
                _BM_CACHE[key] = bm
            y = _flex_attn(q, k, v, block_mask=bm)
        else:
            i = torch.arange(T, device=x.device)
            mask = (i.view(1, 1, T, 1) >= i.view(1, 1, 1, T)) & \
                   (i.view(1, 1, T, 1) - i.view(1, 1, 1, T) < self.window)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.Wo(y.transpose(1, 2).reshape(B, T, D))

    def init_static_state(self, B, device=None, dtype=None):
        """Fixed-address KV ring + 0-d tensor pos, built ONCE per stream.

        k/v are the FULL window, preallocated; decode writes slot pos%window
        in place. mask is a preallocated [1,1,1,W] validity bitmap, flipped
        one slot per step while the window fills (no arange/remainder).
        Same bytes as the eager cache at full window (the 5.4 MB state
        figure is unchanged - this only fixes the addresses)."""
        kw = {} if device is None else {"device": device}
        dt = dtype or torch.float32
        return {"k": torch.zeros(B, self.heads, self.window, self.dh, dtype=dt, **kw),
                "v": torch.zeros(B, self.heads, self.window, self.dh, dtype=dt, **kw),
                "pos": torch.zeros((), dtype=torch.long, **kw),
                "mask": torch.zeros(1, 1, 1, self.window, dtype=torch.bool, **kw)}

    def forward_step_static(self, x, st, full=False):
        """One token on the KV ring: no cat/realloc, no Python-int pos.

        full=False (window still filling): flip one mask slot per step, run
        SDPA under the bitmap. full=True (pos >= window: every slot valid):
        skip the mask entirely (attn_mask=None takes the fused SDPA path,
        ~2.5x the masked call). full is a capture-time constant: callers
        capture/select by KNOWN position (staticize pos + step index), so no
        host sync is ever needed. Ring slot j holds the newest absolute
        position q with q%window == j (keys carry absolute RoPE, so slot
        order is irrelevant once full)."""
        B, D = x.shape
        pos = st["pos"]
        q, k, v = self._qkv_rope(x.unsqueeze(1), pos)  # [B,H,1,dh], pos is a tensor
        idx = torch.remainder(pos, self.window).reshape(1)
        st["k"].index_copy_(2, idx, k)
        st["v"].index_copy_(2, idx, v)
        if full:
            y = F.scaled_dot_product_attention(q, st["k"], st["v"])
        else:
            st["mask"].index_fill_(3, idx, True)
            y = F.scaled_dot_product_attention(q, st["k"], st["v"],
                                               attn_mask=st["mask"])
        st["pos"].add_(1)
        return self.Wo(y.transpose(1, 2).reshape(B, D))

    def forward_chunk_static(self, x, st):
        """T-query chunk on the KV ring. Fixed shapes, in-place updates.

        Queries at absolute positions pos..pos+T-1 (pos = st["pos"] 0-d
        tensor): ring writes at (pos+j)%W, per-query validity mask built
        vectorized from pos (no Python ints), SDPA over the ring, pos += T
        and T mask flips. Same math as T forward_step_static calls.
        """
        B, T, D = x.shape
        pos = st["pos"]
        jq = torch.arange(T, device=x.device)
        pp = pos.reshape(1) + jq  # positions w/o tensor-bound arange
        q, k, v = self._qkv_rope(x, pos, pos_vec=pp)  # [B,H,T,dh]
        slots = torch.remainder(pp, self.window)  # [T]
        st["k"].index_copy_(2, slots, k)
        st["v"].index_copy_(2, slots, v)
        j = torch.arange(self.window, device=x.device)
        d = torch.remainder(pos + jq.unsqueeze(1) - j.unsqueeze(0), self.window)
        fill = torch.clamp(pos.unsqueeze(0) + jq.unsqueeze(0) + 1,
                           max=self.window).unsqueeze(-1)
        mask = d.unsqueeze(0).unsqueeze(0) < fill.unsqueeze(0)  # [1,1,T,W]
        y = F.scaled_dot_product_attention(q, st["k"], st["v"], attn_mask=mask)
        st["pos"].add_(T)
        st["mask"].index_fill_(3, slots, True)
        return self.Wo(y.transpose(1, 2).reshape(B, T, D))

    def forward_step(self, x, st, a1=None):
        """One token [B,D] + KV cache (capped at window) -> (out, new cache).

        Keys are rotated at insert with their absolute position, so the
        trimmed cache stays valid without recompute. The angle for that
        position is computed directly, so there is no ROPE_MAX ceiling and
        decoding past position 8192 works (it used to crash). a1: [(bq,bk)]
        [B,1,dh] pre-rope biases for this token (S1-coupling)."""
        B, D = x.shape
        pos = 0 if st is None or not isinstance(st, dict) else st.get("pos", 0)
        q, k, v = self._qkv_rope(x.unsqueeze(1), pos, a1)  # [B,H,1,Dh]
        if st is None or st.get("k") is None:
            st = {"k": k, "v": v, "pos": pos + 1}
        else:
            st = {"k": torch.cat([st["k"].to(dtype=k.dtype, device=k.device), k], dim=2)[:, :, -self.window:].detach(),
                  "v": torch.cat([st["v"].to(dtype=v.dtype, device=v.device), v], dim=2)[:, :, -self.window:].detach(),
                  "pos": pos + 1}
        y = F.scaled_dot_product_attention(q, st["k"], st["v"])
        return self.Wo(y.transpose(1, 2).reshape(B, D)), st

    def forward_chunk(self, x, st=None):
        """Parallel attention for T tokens [B,T,D] on top of KV cache st -> (out, new state).

        st is {"k": [B,H,S,dh] already rotated, "v": [B,H,S,dh], "pos": int}, or
        None / {"k": None} at position 0. The cached prefix and the new chunk
        are one K/V sequence, and the mask is written in ABSOLUTE positions, so
        a chunk of a 1M-token prompt is the same attention the one-token step
        would have done. Chunked (not T calls of forward_step) because a whole
        chunk of queries is one matmul instead of T tiny ones.
        """
        B, T, D = x.shape
        pos0 = int(st["pos"]) if isinstance(st, dict) and st.get("pos") is not None else 0
        q, k, v = self._qkv_rope(x, pos0)
        S = 0
        if isinstance(st, dict) and st.get("k") is not None:
            S = st["k"].shape[2]
            k = torch.cat([st["k"].to(dtype=k.dtype, device=k.device), k], dim=2)
            v = torch.cat([st["v"].to(dtype=v.dtype, device=v.device), v], dim=2)
        if S:
            i = torch.arange(T, device=x.device)
            kp = torch.arange(pos0 - S, pos0 + T, device=x.device)
            qi = (pos0 + i).view(-1, 1)
            mask = (qi >= kp.view(1, -1)) & (qi - kp.view(1, -1) < self.window)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask.view(1, 1, T, -1))
        else:
            i = torch.arange(T, device=x.device)
            mask = (i.view(1, 1, T, 1) >= i.view(1, 1, 1, T)) & \
                   (i.view(1, 1, T, 1) - i.view(1, 1, 1, T) < self.window)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        new = {"k": k[:, :, -self.window:].detach(), "v": v[:, :, -self.window:].detach(),
               "pos": pos0 + T}
        return self.Wo(y.transpose(1, 2).reshape(B, T, D)), new


class DeltaSlot(nn.Module):
    """S3 Write-Gated Delta Slot: one delta-rule associative matrix S [v,v].

    Per token: k=Wk h, q=RMS(Wq h), u=Wv h; read r=S q; write
    S <- S + g (u - S k) k^T/(||k||^2+eps); out = h + Wo r with Wo zero-init
    (invisible-at-init). g=sig(wg h + b) is aux-supervised (1 on fact tokens,
    ~0 elsewhere). Batch S starts zero per sequence. v=64 full, v=32 tiny.
    """

    def __init__(self, d, v=64):
        super().__init__()
        self.v = v
        self.Wk = nn.Linear(d, v, bias=False)
        self.Wq = nn.Linear(d, v, bias=False)
        self.Wv = nn.Linear(d, v, bias=False)
        self.Wo = nn.Linear(v, d, bias=False)
        self.wg = nn.Linear(d, 1, bias=True)
        for lin in (self.Wk, self.Wq, self.Wv):
            nn.init.normal_(lin.weight, std=0.02)
        nn.init.zeros_(self.Wo.weight)
        nn.init.zeros_(self.wg.weight)
        nn.init.constant_(self.wg.bias, -2.0)  # sparse-write prior: g~=0.12 at init

    def forward_seq(self, H):
        B, T, D = H.shape
        v, dev, dt = self.v, H.device, H.dtype
        S = torch.zeros(B, v, v, device=dev, dtype=dt)
        outs, gates, qs, ks = [], [], [], []
        for t in range(T):
            h = H[:, t]
            k = self.Wk(h)
            q = F.rms_norm(self.Wq(h), (v,))  # mirror the k denominator (review fix)
            u = self.Wv(h)
            g = torch.sigmoid(self.wg(h))  # [B,1]
            r = torch.bmm(S, q.unsqueeze(-1)).squeeze(-1)
            denom = (k.pow(2).sum(-1, keepdim=True).unsqueeze(-1) + 1e-6)
            S = S + g.unsqueeze(-1) * torch.bmm(
                (u - torch.bmm(S, k.unsqueeze(-1)).squeeze(-1)).unsqueeze(-1),
                k.unsqueeze(1)) / denom
            outs.append(h + self.Wo(r))
            gates.append(g.squeeze(-1))
            qs.append(q)
            ks.append(k)
        return (torch.stack(outs, dim=1), torch.stack(gates, dim=1),
                torch.stack(qs, dim=1), torch.stack(ks, dim=1))


class DeltaSlotC(nn.Module):
    """S3c: content-addressed delta slot with supervised WRITE and READ gates.

    Additive follow-up to DeltaSlot (S3 was killed: soft dense writes let ~300
    filler tokens swamp 8 facts). Same single delta-rule store S [v,v] and the
    same read r = S q, so capacity and state size are unchanged. What differs:
      - SYMMETRIC ADDRESSING: k is RMS-normalized like q (write and read use
        the same cosine-like geometry) and Wq/Wk carry a learned bias (an
        origin shift in address space -- still content-only, no position term).
      - READ GATE: rg = sigmoid(wr h / tau_r) scales the retrieved vector
        before W_o, so memory is injected only where the content is a query
        (supervised by free labels: key and answer positions). The read is by
        content match S q; there is no recency term anywhere.
      - WRITE TEMPERATURE: g = sigmoid(wg h / tau), tau annealed by the
        harness (1 -> 0.25) so the gate can become near-binary. The loss
        (class-balanced BCE + negative-write L1 curriculum) lives in the
        harness: the model exposes gates, it does not hide a training policy.
    forward_seq returns (outs, write_gates, qs, ks) exactly like DeltaSlot so
    ProcLMv2.forward_mem works unchanged; read gates are stashed in
    self.last_read [B,T].
    """

    def __init__(self, d, v=64):
        super().__init__()
        self.v = v
        self.Wk = nn.Linear(d, v, bias=True)
        self.Wq = nn.Linear(d, v, bias=True)
        self.Wv = nn.Linear(d, v, bias=False)
        self.Wo = nn.Linear(v, d, bias=False)
        self.wg = nn.Linear(d, 1, bias=True)
        self.wr = nn.Linear(d, 1, bias=True)
        for lin in (self.Wk, self.Wq, self.Wv):
            nn.init.normal_(lin.weight, std=0.02)
        nn.init.zeros_(self.Wk.bias)
        nn.init.zeros_(self.Wq.bias)
        nn.init.zeros_(self.Wo.weight)
        nn.init.zeros_(self.wg.weight)
        nn.init.constant_(self.wg.bias, -2.0)  # sparse-write prior (as S3)
        nn.init.zeros_(self.wr.weight)
        nn.init.constant_(self.wr.bias, -2.0)  # sparse-read prior
        # 0-d buffers (not Python floats): identical eager math, but
        # torch.compile does not recompile when the harness fills new values
        self.register_buffer("tau", torch.tensor(1.0))
        self.register_buffer("tau_r", torch.tensor(1.0))
        self.last_read = None

    def forward_seq(self, H):
        B, T, D = H.shape
        v, dev, dt = self.v, H.device, H.dtype
        # Hoisted (identical math): per-position linears/norms/gates run once
        # on [B,T,*] instead of once per loop iteration (fewer launches).
        K = F.rms_norm(self.Wk(H), (v,))          # [B,T,v]
        Q = F.rms_norm(self.Wq(H), (v,))          # [B,T,v]
        U = self.Wv(H)                            # [B,T,v]
        G = torch.sigmoid(self.wg(H) / self.tau)  # [B,T,1]
        RG = torch.sigmoid(self.wr(H) / self.tau_r)
        S = torch.zeros(B, v, v, device=dev, dtype=dt)
        outs, gates, qs, ks, rgs = [], [], [], [], []
        for t in range(T):
            h = H[:, t]
            k, q, u = K[:, t], Q[:, t], U[:, t]
            g, rg = G[:, t], RG[:, t]              # [B,1]
            r = torch.bmm(S, q.unsqueeze(-1)).squeeze(-1)
            denom = (k.pow(2).sum(-1, keepdim=True).unsqueeze(-1) + 1e-6)
            S = S + g.unsqueeze(-1) * torch.bmm(
                (u - torch.bmm(S, k.unsqueeze(-1)).squeeze(-1)).unsqueeze(-1),
                k.unsqueeze(1)) / denom
            outs.append(h + self.Wo(r * rg))
            gates.append(g.squeeze(-1))
            qs.append(q)
            ks.append(k)
            rgs.append(rg.squeeze(-1))
        self.last_read = torch.stack(rgs, dim=1)
        return (torch.stack(outs, dim=1), torch.stack(gates, dim=1),
                torch.stack(qs, dim=1), torch.stack(ks, dim=1))


class HybridBlock(ProcBlock):
    """PGLR block with the recurrence swapped for sliding-window attention."""

    def __init__(self, d, mlp, k=4, heads=8, window=256):
        super().__init__(d, mlp, k, pglr=False)
        self.attn = SlidingWindowAttn(d, heads, window)
        # A1 coupling: significance bias on q/k (zero-init = invisible until
        # trained). Shared 16x32 table lives on the model (same s as PVG).
        self.a1_Aq = nn.Linear(32, self.attn.dh, bias=False)
        self.a1_Ak = nn.Linear(32, self.attn.dh, bias=False)
        nn.init.zeros_(self.a1_Aq.weight)
        nn.init.zeros_(self.a1_Ak.weight)

    def init_state(self, B, device=None, dtype=None):
        """Hybrid schema: conv buffer + KV cache (no recurrence h)."""
        kw = {} if device is None else {"device": device}
        return {"conv": torch.zeros(B, self.conv.kernel_size[0] - 1, self.n1.w.shape[0],
                                    dtype=dtype or self.n1.w.dtype, **kw),
                "kv": None}

    def mixer(self, hn, st=None, gate_bias=None, forcing=None, return_H=False, pvg=None, a1=None,
              b1=None):
        """Attention mixer. st=None is the training path (whole sequence, no
        cache); with a state the chunk runs parallel on top of the KV cache.
        gate_bias/forcing are PGLR-only and ignored here (attention has no
        gates/scan); return_H yields None for the trajectory slot so loop
        drivers can treat both block types uniformly. pvg likewise ignored.
        a1: optional (ids [...], table [16,32]) - significance bias on q/k
        (S1-coupling); EMPTY(16) masks to zero. Chunk path ignores it."""
        ab = None
        if a1 is not None:
            ids, table = a1
            e = table[ids.clamp(0, 15)]
            m = (ids != 16).to(dtype=hn.dtype).unsqueeze(-1)
            ab = (self.a1_Aq(e) * m, self.a1_Ak(e) * m)
        if st is None:
            y = self.attn(hn, a1=ab)
        else:
            y, _ = self.attn.forward_chunk(hn, st.get("kv"))
        return (y, None, None) if return_H else (y, None)

    def init_static_state(self, B, device=None, dtype=None):
        dt = dtype or self.n1.w.dtype
        kw = {} if device is None else {"device": device}
        return {"conv": torch.zeros(B, self.conv.kernel_size[0] - 1,
                                    self.n1.w.shape[0], dtype=dt, **kw),
                "kv": self.attn.init_static_state(B, device=device, dtype=dt)}

    def forward_step_static(self, x, st, full=False):
        """One token, fixed addresses (see ProcBlock.forward_step_static)."""
        xn = self.n1(x)
        w = torch.cat([st["conv"], xn.unsqueeze(1)], dim=1)
        Wt = self.conv.weight.squeeze(1).transpose(0, 1)     # [k,D], views (free)
        c = (w * Wt).sum(1)
        if self.conv.bias is not None:
            c = c + self.conv.bias
        h = x + c * 0.5
        y = self.attn.forward_step_static(self.n2(h), st["kv"], full)
        out = h + self.Wv(y)
        m = self.n4(out)
        out = out + self.W2(F.silu(self.W1(m)))
        st["conv"].copy_(w[:, 1:, :])
        return out

    def forward_chunk_static(self, x, st):
        """T-token chunk, fixed addresses (see ProcBlock.forward_chunk_static)."""
        B, T, D = x.shape
        xn = self.n1(x)
        kk = self.conv.kernel_size[0]
        w = torch.cat([st["conv"], xn], dim=1)
        c = F.conv1d(w.transpose(1, 2), self.conv.weight, self.conv.bias,
                     groups=self.conv.groups)
        h = x + c.transpose(1, 2) * 0.5
        y = self.attn.forward_chunk_static(self.n2(h), st["kv"])
        out = h + self.Wv(y)
        m = self.n4(out)
        out = out + self.W2(F.silu(self.W1(m)))
        if kk > 1:
            st["conv"].copy_(w[:, -(kk - 1):, :])
        return out

    def forward_step(self, x, st, pvg=None, a1=None, b1=None):
        if st is None:
            st = self.init_state(x.shape[0], device=x.device, dtype=x.dtype)
        xn = self.n1(x)
        w = torch.cat([st["conv"].to(dtype=x.dtype, device=x.device), xn.unsqueeze(1)], dim=1)
        # Manual k-tap depthwise dot (see ProcBlock.forward_step): single output
        # position, no conv1d dispatch.
        Wt = self.conv.weight.to(x.dtype).squeeze(1).transpose(0, 1)  # [k,D]
        c = (w * Wt).sum(1)
        if self.conv.bias is not None:
            c = c + self.conv.bias.to(x.dtype)
        h = x + c * 0.5
        ab = None
        if a1 is not None:
            ids, table = a1
            e = table[ids.clamp(0, 15)]
            m = (ids != 16).to(dtype=x.dtype).unsqueeze(-1)
            ab = (self.a1_Aq(e).unsqueeze(1) * m.unsqueeze(1),
                  self.a1_Ak(e).unsqueeze(1) * m.unsqueeze(1))
        y, kv = self.attn.forward_step(self.n2(h), st["kv"], a1=ab)
        out = h + self.Wv(y)
        m = self.n4(out)
        out = out + self.W2(F.silu(self.W1(m)))
        return out, {"conv": w[:, 1:, :].detach(), "kv": kv}

    def forward_chunk(self, x, st=None):
        """Parallel prefill of T tokens on top of the streaming state.

        Same math as T calls of forward_step (conv samples and the KV cache
        carry over), T matmul rows wide. Whole chunk returned, like
        ProcBlock.forward_chunk.
        """
        B, T, D = x.shape
        if st is None:
            st = self.init_state(B, device=x.device, dtype=x.dtype)
        xn = self.n1(x)
        kk = self.conv.kernel_size[0]
        w = torch.cat([st["conv"].to(dtype=x.dtype, device=x.device), xn], dim=1)
        c = F.conv1d(w.transpose(1, 2), self.conv.weight.to(x.dtype),
                     self.conv.bias.to(x.dtype) if self.conv.bias is not None else None,
                     groups=self.conv.groups)
        h = x + c.transpose(1, 2) * 0.5
        y, kv = self.attn.forward_chunk(self.n2(h), st["kv"])
        out = h + self.Wv(y)
        m = self.n4(out)
        out = out + self.W2(F.silu(self.W1(m)))
        keep = w[:, -(kk - 1):, :] if kk > 1 else w[:, 0:0, :]  # -0 == 0: k=1 keeps nothing
        new = {"conv": keep.detach(), "kv": kv}
        return out, new


class ProcLM(nn.Module):
    _U_is_q = False  # class default; inject_w8a16 sets the instance flag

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
        if self._U_is_q:  # tied E/U quantized in place (uquant: GO)
            return w8a16_linear(x, self._Uq, self._Us, None)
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

    def init_static_states(self, B, device=None, dtype=None):
        """Fixed-address states for every block, built ONCE per stream."""
        return [b.init_static_state(B, device=device, dtype=dtype) for b in self.blocks]

    def staticize_states(self, states, device=None, dtype=None):
        """Convert eager (prefill) states to fixed-address static states.

        The decode graph can only start from static buffers, but prompts are
        prefills (eager path). Eager KV [B,H,S,dh] holds absolute positions
        pos-S..pos-1 (state "pos" counts tokens seen); each entry lands in
        ring slot abs%window. conv/h copy over. Returns fresh buffers (safe
        to capture) + the static pos equals the eager pos, so continuation
        matches the eager path token for token (proven, not assumed)."""
        dev = device or next(self.parameters()).device
        dt = dtype or next(self.parameters()).dtype
        out = []
        for b, st in zip(self.blocks, states):
            if "kv" in st and isinstance(st["kv"], dict) and st["kv"].get("k") is not None:
                ek, ev, epos = st["kv"]["k"], st["kv"]["v"], int(st["kv"].get("pos", 0))
                S = ek.shape[2]
                k = torch.zeros(ek.shape[0], ek.shape[1], b.attn.window, ek.shape[3],
                                dtype=dt, device=dev)
                v = torch.zeros_like(k)
                mask = torch.zeros(1, 1, 1, b.attn.window, dtype=torch.bool,
                                   device=dev)
                if S:
                    slots = ((epos - S + torch.arange(S, device=dev)) % b.attn.window)
                    k.index_copy_(2, slots, ek.to(dtype=dt, device=dev))
                    v.index_copy_(2, slots, ev.to(dtype=dt, device=dev))
                    mask.index_fill_(3, slots, True)
                kv = {"k": k, "v": v, "mask": mask,
                      "pos": torch.zeros((), dtype=torch.long, device=dev).add_(epos)}
                out.append({"conv": st["conv"].to(dtype=dt, device=dev).clone(), "kv": kv})
            else:
                out.append({k_: (v_.to(dtype=dt, device=dev).clone()
                                 if torch.is_tensor(v_) else v_)
                            for k_, v_ in st.items()})
        return out

    def forward_verify_static(self, ids, states, out):
        """Parallel verify of K tokens: ids [B,K] -> out [B,K,V] (in place).

        Same math as K forward_step_static calls; ADVANCES the static states
        by K (callers back them up first for rollback). Fixed K per capture.
        Used by speculative-lookup verification (K=2..4 graphs).
        """
        x = self.E(ids)
        for b, st in zip(self.blocks, states):
            x = b.forward_chunk_static(x, st)
        out.copy_(self.unembed(self.nout(x)))
        return out

    def forward_step_static(self, ids, states, out, full=False):
        """Compiled-region decode body: ids [B] -> out [B,vocab] (in place).

        states: static buffers (init_static_states or staticize_states).
        full: capture-time constant - True iff ALL positions in this call
        have pos >= window (KV ring completely valid), letting attention
        skip the mask (attn_mask=None, ~2.5x). Callers select by KNOWN
        position (staticize pos + step index); NEVER True while any slot
        is empty (the model would read zeros). PGLR blocks ignore it.
        No None checks, no realloc, no host sync - this is what gets compiled
        (torch.compile) or captured (CUDA graphs). Sampling stays outside:
        the caller reads `out`, draws, and feeds the next ids buffer."""
        x = self.E(ids)
        for b, st in zip(self.blocks, states):
            x = (b.forward_step_static(x, st, full) if isinstance(b, HybridBlock)
                 else b.forward_step_static(x, st))
        out.copy_(self.unembed(self.nout(x)))
        return out

    def forward_step(self, ids, states):
        """Streaming: ids [B] token ids, states list per block (or None).
        Returns (logits [B,vocab], new states). Exact match of forward()."""
        if getattr(self, "loop_enabled", False):
            raise RuntimeError("looped streaming not implemented: use forward() (see forward_loop TODO)")
        x = self.E(ids)
        new_states = []
        for b, st in zip(self.blocks, states if states is not None else [None] * len(self.blocks)):
            x, st2 = b.forward_step(x, st)
            new_states.append(st2)
        return self.unembed(self.nout(x)), new_states

    def prefill(self, ids, states=None, chunk=1024, last_only=True):
        """Chunked PARALLEL prefill: ids [B,T] -> (logits, new states).

        Before the parallel prefill below, the stateful path was the only way to
        feed a prompt: one token at a time (~53 tok/s on CPU back then), which put a
        1M-token prompt at ~5 hours. Here every chunk runs the training-time
        parallel forward - fat matmuls plus ONE parallel scan over the chunk -
        while the streaming state (conv samples, recurrence h, KV cache) is
        carried across chunk boundaries. Same numbers forward_step would have
        produced: on v3, max |logit diff| 3.3e-05 vs both the training forward
        and the token-by-token path, 100% top-1 agreement over 1024 positions
        (scripts/longctx_check.py section 2), just at GEMM speed.

        Memory is O(chunk), not O(T), so T can be arbitrarily large; the KV
        cache stays capped at the window. last_only=True returns just the final
        position's logits [B,V] (all a sampler needs), last_only=False returns
        [B,T,V] and then T must fit in RAM.
        """
        if getattr(self, "loop_enabled", False):
            raise RuntimeError("looped streaming not implemented: use forward() (see forward_loop TODO)")
        states = list(states) if states is not None else [None] * len(self.blocks)
        T = ids.shape[1]
        if chunk is None or T <= chunk:
            h, states = self._prefill_chunk(ids, states)
            return (self.unembed(self.nout(h[:, -1])) if last_only
                    else self.unembed(self.nout(h))), states
        if last_only:
            h = None
            for s in range(0, T, chunk):  # only the last chunk's hidden is used
                h, states = self._prefill_chunk(ids[:, s:s + chunk], states, keep_last=True)
            return self.unembed(self.nout(h[:, -1])), states
        hs = []
        for s in range(0, T, chunk):
            h, states = self._prefill_chunk(ids[:, s:s + chunk], states)
            hs.append(h)
        return self.unembed(self.nout(torch.cat(hs, dim=1))), states

    def _prefill_chunk(self, ids, states, keep_last=False):
        """One chunk through every block (new states written back in place).

        Returns the chunk's hidden states [B,T,D], or just the last position
        [B,1,D] when keep_last (a sampler never looks at the rest). Slicing
        happens here, after the last block - never inside a block.
        """
        x = self.E(ids)
        for j, b in enumerate(self.blocks):
            x, states[j] = b.forward_chunk(x, states[j])
        return (x[:, -1:] if keep_last else x), states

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

        # --- LoopCore-2 adapter (Huginn-style loop on the frozen backbone) ---
        # Gate: one Linear(2d->1) shared across passes, bias init +1.0 (OPEN,
        # sigmoid(1) ~= 0.73). loop_embed0: exact zeros, FROZEN (so the pass-0
        # core input IS prelude_out). loop_embed1: trainable N(0,0.02).
        # New params ~2.5k at d=640 (gate 1281 + 2x640 embeds, RMS is free).
        # Inactive unless init_loop() is called; base forward() is untouched.
        # T-Ladder adds loop_beta_f/i [P,D] (pass-conditioned gate biases,
        # shared across looped PGLR blocks; ~4d params); CPF adds loop_carry
        # [D] (cross-pass forcing strength; d params). loop_mode selects the
        # mechanism: "reset" (junction-only, the original), "tlader", "cpf",
        # "both". Base and reset paths are bit-identical to before.
        # TODO(streaming): forward_step_looped / looped prefill do not exist
        # yet - the pilot uses plain forward() only. forward_step/prefill/
        # forward_chunk below still run the BASE path even when loop_enabled.
        # Block-level forward_step/chunk already accept gate_bias (pass index
        # threads through); CPF single-token forcing also still TODO.
        self.loop_gate = nn.Linear(2 * d, 1, bias=True)
        nn.init.normal_(self.loop_gate.weight, std=0.02)
        nn.init.constant_(self.loop_gate.bias, 1.0)
        self.loop_embed0 = nn.Parameter(torch.zeros(d), requires_grad=False)
        self.loop_embed1 = nn.Parameter(torch.randn(d) * 0.02)
        self.loop_beta_f = nn.Parameter(torch.zeros(2, d))  # T-Ladder: pass timescales
        self.loop_beta_i = nn.Parameter(torch.zeros(2, d))
        self.loop_beta_f.data[0].fill_(-1.0)  # pass 0 FAST: sigmoid(2-1)=0.73, tau~4
        self.loop_beta_f.data[1].fill_(+3.0)  # pass 1 SLOW: sigmoid(2+3)=0.993, tau~150
        self.loop_carry = nn.Parameter(torch.zeros(d))  # CPF: sigmoid(0)=0.5 forcing
        # --- S1 Place-Value Gating (post-launch lineage; tiny-validated first) ---
        # pv_table: shared 16x32 significance embeddings (s=0..15, R2L digit index;
        # s=16 EMPTY masks to zero bias). Per-PGLR-block Uf/Ui project to gate
        # biases. pv_lenhead: direct-mode answer-length predictor (L^ 1..7+other).
        # Zero-visibility at init (U zero) and inactive unless forward_pvg is used.
        self.pv_table = nn.Parameter(torch.randn(16, 32) * 0.02)
        self.pv_lenhead = nn.Linear(d, 8, bias=True)
        nn.init.normal_(self.pv_lenhead.weight, std=0.02)
        nn.init.zeros_(self.pv_lenhead.bias)
        # --- S3 Write-Gated Delta Slot (post-launch lineage; tiny-validated first) ---
        # Created by init_mem (None until then); forward_mem threads it after the
        # deep attention block. Invisible at init (Wo zero); pre-mem ckpts load.
        self.mem = None
        self.mem_after = None
        self.loop_enabled = False
        self.loop_mode = "reset"
        self.loop_passes = 2
        self.loop_prelude_n = 4    # prelude = blocks [0, prelude_n)
        self.loop_core_end = 12    # core = blocks [prelude_n, core_end)
        self.loop_stats = {}       # side-channel: g0/g1 means, |h2|/|h1|

    def init_loop(self, prelude_n=4, core_end=12, passes=2, mode="reset"):
        """Enable the looped forward (call BEFORE building optimizers).

        prelude = blocks [0, prelude_n), core = [prelude_n, core_end) run
        `passes` times with SHARED weights, coda = [core_end, L). v3.1:
        prelude 0-3, core 4-11 (both SWA layers), coda 12-15.
        passes=1 is the base path (bit-for-bit parity check), 2 is the pilot.
        mode: "reset" (junction-only, original), "tlader" (pass-conditioned
        gate biases), "cpf" (pass-1 scan forced by pass-0 H), "both".
        """
        L = len(self.blocks)
        assert 0 < prelude_n < core_end <= L, \
            f"loop range [{prelude_n},{core_end}) invalid for {L} blocks"
        assert passes in (1, 2), f"loop passes must be 1 or 2, got {passes}"
        assert mode in ("reset", "tlader", "cpf", "both"), f"unknown loop mode {mode!r}"
        self.loop_prelude_n, self.loop_core_end = prelude_n, core_end
        self.loop_passes = passes
        self.loop_mode = mode
        self.loop_enabled = True
        return self

    def forward(self, ids):
        if getattr(self, "loop_enabled", False):
            return self.forward_loop(ids)
        return super().forward(ids)

    def _loop_run(self, blocks, x):
        """Run a block slice, honoring --ckpt_blocks like forward()."""
        if self.ckpt_blocks:
            from torch.utils.checkpoint import checkpoint
            for b in blocks:
                x = checkpoint(b, x, use_reentrant=False)
        else:
            for b in blocks:
                x = b(x)
        return x

    def _loop_run_core(self, blocks, x, gate_bias=None, forcing=None, collect_H=False):
        """Run the looped core with optional per-pass extras.

        gate_bias: (bf [D], bi [D]) for this pass (T-Ladder), or None.
        forcing: (F_list, carry) with F_list aligned to blocks (H trajectory
        or None per block) + shared carry [D] (CPF), or None.
        collect_H: also return per-block H trajectories (pass 0 under CPF).
        The all-None path delegates to _loop_run (ckpt honored, bit-identical);
        extras run eager (checkpoint() takes plain tensor args only).
        """
        if gate_bias is None and forcing is None and not collect_H:
            return self._loop_run(blocks, x), None
        Hs, F_list, carry = [], forcing[0] if forcing else None, forcing[1] if forcing else None
        for j, b in enumerate(blocks):
            Fj = F_list[j] if F_list is not None else None
            farg = (Fj, carry) if Fj is not None else None
            if collect_H:
                x, H = b.forward(x, gate_bias=gate_bias, forcing=farg, return_H=True)
                Hs.append(H)
            else:
                x = b.forward(x, gate_bias=gate_bias, forcing=farg)
        return x, (Hs if collect_H else None)

    def forward_pvg(self, ids, s, lpos=None):
        """Forward with S1 significance biases: s [B,T] long (0..15 R2L digit
        index, 16 EMPTY). Eager full-sequence path (tiny models; ckpt_blocks not
        honored here). Returns (logits [B,T,V], len_logits [B,8]) with L^ read
        at lpos ([B] prompt-end indices; default last position, train-only on
        unpadded inputs)."""
        x = self.E(ids)
        pvg = (s, self.pv_table)
        for b in self.blocks:
            x = b.forward(x, pvg=pvg)  # HybridBlock inherits forward, ignores pvg in mixer
        h = self.nout(x)
        hl = h[torch.arange(h.shape[0], device=h.device), lpos] if lpos is not None else h[:, -1]
        return self.unembed(h), self.pv_lenhead(hl)

    def forward_a1(self, ids, s, lpos=None):
        """Forward with S1-coupling: significance bias on attention q/k (shared
        pv_table, same s semantics as PVG). PGLR blocks run base; hybrid blocks
        get a1=(s, table). L^ head shared (lpos: prompt-end indices). Eager."""
        x = self.E(ids)
        a1 = (s, self.pv_table)
        for b in self.blocks:
            x = b.forward(x, a1=a1) if isinstance(b, HybridBlock) else b.forward(x)
        h = self.nout(x)
        hl = h[torch.arange(h.shape[0], device=h.device), lpos] if lpos is not None else h[:, -1]
        return self.unembed(h), self.pv_lenhead(hl)

    def init_mem(self, v=64, after_block=None):
        """Create the S3 slot (call BEFORE building optimizers).

        v: slot width (64 full, 32 tiny). after_block: block index AFTER which
        the slot reads/writes (default: the deepest attention block - exact
        local evidence written just before it leaves the window).
        """
        if after_block is None:
            attn_pos = [i for i, b in enumerate(self.blocks) if isinstance(b, HybridBlock)]
            after_block = max(attn_pos) if attn_pos else len(self.blocks) - 1
        d = self.E.weight.shape[1]
        self.mem = DeltaSlot(d, v)
        self.mem_after = after_block
        return self

    def forward_mem(self, ids):
        """Forward with the S3 slot: blocks[:k+1] in parallel, slot loops over T
        (the only cross-token recurrence besides the scans), blocks[k+1:] in
        parallel. Returns (logits, gates [B,T], qs [B,T,v], ks [B,T,v]).
        Eager (tiny models; ckpt_blocks not honored here)."""
        assert self.mem is not None, "forward_mem needs init_mem() first"
        x = self.E(ids)
        for b in self.blocks[:self.mem_after + 1]:
            x = b(x)
        x, gates, qs, ks = self.mem.forward_seq(x)
        for b in self.blocks[self.mem_after + 1:]:
            x = b(x)
        return self.unembed(self.nout(x)), gates, qs, ks

    def forward_b1(self, ids, b):
        """Forward with B1 column-boundary forget reset: f *= (1-h*b), h per
        block (sigmoid hardness, init soft). b [B,T] 0/1 from the harness (1 on
        the first token of a new column/number). L^ head shared. Eager."""
        x = self.E(ids)
        for blk in self.blocks:
            x = blk.forward(x, b1=b)
        h = self.nout(x)
        return self.unembed(h), self.pv_lenhead(h[:, -1])

    def forward_r1(self, ids, K=2):
        """R1 loop-for-DEPTH forward: ONE horizontal scan per block, then K
        channel-MLP iterations per position (ProcBlock.depth_loop).

        R1 vertical/horizontal separation: the scan builds H once and the
        inner loop reads it frozen; the S_{t-1}->S_t transition fires exactly
        once per token. R2: h0 is re-added every iteration. K=1 is
        bit-identical to forward() (asserted in scripts/r1_tiny.py); the tiny
        harness scans K in {1,2,4}. HybridBlock (attention) blocks have no
        horizontal scan state and run the base path unchanged. Zero new
        params: pure weight reuse. Eager (tiny models; ckpt_blocks not
        honored here).
        """
        assert K >= 1, f"depth iterations must be >= 1, got {K}"
        x = self.E(ids)
        for b in self.blocks:
            if isinstance(b, HybridBlock):
                x = b(x)  # no horizontal scan state to freeze: base path
                continue
            T = x.shape[1]
            h = x + b.conv(b.n1(x).transpose(1, 2))[:, :, :T].transpose(1, 2) * 0.5
            # the ONE scan for this sequence; H is frozen for all K iterations
            _, _, H = b.mixer(b.n2(h), None, return_H=True)
            x = b.depth_loop(x, H, None, K)
        return self.unembed(self.nout(x))

    def forward_loop(self, ids, passes=None):
        """Looped forward: prelude once, core `passes`x (shared), coda once.

        Junction per pass t: inp = h + prelude_out + loop_embed[t] (t=0
        short-circuits to prelude_out itself: h0 and loop_embed0 are exact
        zeros, so c0 is bit-identical to the base core computation); c =
        core(inp); g = sigmoid(Gate([RMS(c), RMS(h)]) + b); h += g*(c-h).
        mode "reset": each pass re-scans PGLR from h0=0 (no recurrent state
        crosses passes) and recomputes attention; autograd flows through both
        passes. "tlader" adds pass-conditioned gate biases (beta_f/beta_i[t])
        to core PGLR blocks; "cpf" forces the pass-1 PGLR scans with the
        pass-0 H trajectories (Bc += sigmoid(carry)*F); "both" runs both.
        """
        P = self.loop_passes if passes is None else passes
        if P == 1:
            return super().forward(ids)  # T=1 IS base: parity by construction
        assert P == 2, f"loop passes must be 1 or 2, got {P}"
        mode = getattr(self, "loop_mode", "reset")
        use_beta = mode in ("tlader", "both")
        use_cpf = mode in ("cpf", "both")
        pn, ce = self.loop_prelude_n, self.loop_core_end
        prelude_out = self._loop_run(self.blocks[:pn], self.E(ids))
        h = torch.zeros_like(prelude_out)
        gmeans, hs = [], []
        F_cache = None  # pass-0 H trajectories, consumed by pass 1 under CPF
        for t in range(2):
            emb = self.loop_embed0 if t == 0 else self.loop_embed1
            inp = prelude_out if t == 0 else h + prelude_out + emb
            gb = (self.loop_beta_f[t], self.loop_beta_i[t]) if use_beta else None
            forcing = (F_cache, self.loop_carry) if (use_cpf and F_cache is not None) else None
            c, Hs = self._loop_run_core(self.blocks[pn:ce], inp, gb, forcing,
                                        collect_H=(use_cpf and t == 0))
            if use_cpf and t == 0:
                F_cache = Hs
            # parameter-free RMS (no scale): the adapter stays gate+embeds.
            cn = c * torch.rsqrt(c.pow(2).mean(-1, keepdim=True) + 1e-6)
            hn = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-6)
            g = torch.sigmoid(self.loop_gate(torch.cat([cn, hn], dim=-1)))
            h = h + g * (c - h)
            gmeans.append(g.detach().mean())
            hs.append(h.detach())
        with torch.no_grad():
            self.loop_stats = {
                "g0": gmeans[0], "g1": gmeans[1],
                "h_ratio": hs[1].float().norm() / hs[0].float().norm().clamp_min(1e-12),
                "beta_sep": (self.loop_beta_f[1] - self.loop_beta_f[0]).mean(),
                "carry": torch.sigmoid(self.loop_carry).mean(),
            }
        return self.unembed(self.nout(self._loop_run(self.blocks[ce:], h)))

    # forward_step inherited from ProcLM (exact streaming for both block types)


def freeze_for_loop(model, prelude_n=4, core_end=12):
    """Freeze everything except the loop core + loop adapter (+ U).

    Frozen: E, nout, blocks [0, prelude_n) and [core_end, L). Trainable: core
    blocks, loop_gate/loop_embed1/loop_beta_f/loop_beta_i/loop_carry, and U
    (the output projection is NOT in the LoopCore-2 freeze list, so it stays
    trainable per spec).
    Call BEFORE optimizer construction (split_params skips requires_grad=False).
    Returns (n_trainable, n_frozen) param counts.
    """
    assert hasattr(model, "loop_gate"), "freeze_for_loop needs ProcLMv2 (call init_loop first)"
    model.E.requires_grad_(False)
    model.nout.requires_grad_(False)
    for i, b in enumerate(model.blocks):
        if i < prelude_n or i >= core_end:
            b.requires_grad_(False)
    tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    fr = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    return tr, fr


def model_device(model):
    """Device of model parameters (train on cuda, chat on cpu - shared code)."""
    p = next(model.parameters(), None)
    if p is not None:
        return p.device
    b = next(model.buffers(), None)
    if b is not None:
        return b.device
    return torch.device("cpu")


INFER_DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}


def apply_dtype(model, dtype="fp32"):
    """Cast a model for inference. Decode speeds re-measured 2026-12-07 on the
    v3.1 release (max-performance mode, warmed clocks, i7-11800H + 3070
    Laptop); scores are v3-base with the v3.1 numbers beside them:

    | dtype | CPU B=1 | CPU B=128 sampled | GPU B=1 sampled | GPU B=128 sampled | VAL (frozen v3) | 53-task |
    |---|---|---|---|---|---|---|
    | fp32 | ~98 (compiled) | ~1,000 (eager) | ~340 (gsample) | ~10,000 (gsample) | 2.1113 (reference) | 18/53 (v3.1: 36/53) |
    | bf16 | ~100 (eager) | - | ~400 (gsample) | ~24,000 (gsample) | 2.107 | 17/53 (v3.1: 36/53, no flip) |
    | fp16 | 10 (CPU: no FMA) | - | ~380 (gsample, exact on probe) | - | - | GPU-only precision |
    | int8 | 113 | - | - | - | 2.2641 | dynamic: fast but unfaithful (15% greedy agree), opt-in only |

    dtype="auto" = bf16 on CUDA (it halves a long prefill, 22k -> 45k tok/s,
    and is a wash for decode, which is kernel-launch bound at ~5.5 ms/step),
    fp32 on CPU (bf16 there is 1.4x but flips a greedy v3 task, so the tracked
    numbers stay fp32; on v3.1 bf16 matches at 36/53). bf16 halves the weight
    bytes and is the precision the model was trained in, so the loss itself is
    unchanged - but a v3 task flipped, which is why every eval entry point
    defaults to fp32. int8 is validated on forward() only, not on the
    streaming paths.
    """
    if dtype == "auto":
        dtype = "bf16" if next(model.parameters()).is_cuda else "fp32"
    if dtype in ("int8", "qint8"):
        import torch.ao.quantization as q
        return q.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
    if dtype == "w8a16":
        from procai.w8a16_cuda import inject_w8a16
        return inject_w8a16(model)[0]
    if getattr(model, "_w8a16", False):
        raise ValueError("model is W8A16-quantized: recasting would silently "
                         "corrupt the int8/bf16 storage; reload the checkpoint")
    if dtype not in INFER_DTYPES:
        raise ValueError(f"unknown dtype {dtype!r}, pick one of "
                         f"{sorted(INFER_DTYPES) + ['int8', 'w8a16', 'auto']}")
    return model.to(INFER_DTYPES[dtype])


def cosine_lr(step, total, base, floor=0.1):
    p = min(max(step / max(1, total), 0.0), 1.0)
    return base * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * p)))


def cfg_key(cfg):
    """Normalized arch identity for resume compat checks. Accepts legacy
    3-tuples (vocab, d, layers) and new 4-tuples (vocab, d, layers, opts).
    Compares the full arch (attn map, heads, window included)."""
    if len(cfg) == 3:
        vocab, d, layers = cfg
        return (vocab, d, layers, False, False, (), 8, 256)
    vocab, d, layers, opts = cfg
    return (vocab, d, layers, bool(opts.get("hybrid")), bool(opts.get("tie")),
            tuple(opts.get("attn_at", ())), opts.get("heads", 8), opts.get("window", 256))


# --------------------------------------------------------------------------- #
# ProcAI v4: Multi-Head Gated Delta + Manifold-Constrained Hyper-Connections
#
# Transcribed from docs/V4_PROPOSAL.md (see also docs/V4_REVIEW.md, which
# BLOCKS pretraining until its gates pass). Nothing below is instantiated
# by training or inference yet: no model_from_ckpt branch, no --arch flag.
# Each piece lands with a proof script first (scripts/v4_mixer_check.py).
# --------------------------------------------------------------------------- #

def _sinkhorn_knopp(logits, iters=4):
    """Project [..., n, n] onto a doubly stochastic matrix (mHC stability)."""
    P = torch.exp(logits.float() - logits.float().amax(dim=-1, keepdim=True))
    for _ in range(iters):
        P = P / (P.sum(dim=-1, keepdim=True) + 1e-6)
        P = P / (P.sum(dim=-2, keepdim=True) + 1e-6)
    return P.to(logits.dtype)


class HyperConnections(nn.Module):
    """Manifold-Constrained Hyper-Connections (n parallel residual streams).

    Keeps [..., n, D] outside sub-layers but feeds only [..., D] into
    mixer/MLP. Initialized near identity on stream 0 so step 0 does not
    skew gradients.
    """

    def __init__(self, d, n_streams=4):
        super().__init__()
        self.n = n_streams
        self.norm = RMSNorm(d)
        # Dynamic modulation from stream mean + static base
        self.proj = nn.Linear(d, n_streams * n_streams + 2 * n_streams, bias=False)
        nn.init.zeros_(self.proj.weight)
        self.hc_scale = nn.Parameter(torch.tensor(0.05))

        res_init = torch.full((n_streams, n_streams), -3.0)
        res_init.fill_diagonal_(3.0)
        self.hc_res_bias = nn.Parameter(res_init)

        pre_init = torch.full((n_streams,), -2.0)
        pre_init[0] = 2.0
        self.hc_pre_bias = nn.Parameter(pre_init)

        post_init = torch.zeros(n_streams)
        post_init[0] = 1.0
        self.hc_post_bias = nn.Parameter(post_init)

    def _coeffs(self, X):
        # X: [..., n, D]
        mean_x = self.norm(X.mean(dim=-2))
        dyn = self.proj(mean_x) * self.hc_scale
        n = self.n
        d_res, d_pre, d_post = dyn.split([n * n, n, n], dim=-1)
        H_res = _sinkhorn_knopp(self.hc_res_bias + d_res.unflatten(-1, (n, n)))
        H_pre = torch.softmax(self.hc_pre_bias + d_pre, dim=-1)
        H_post = 2.0 * torch.sigmoid(self.hc_post_bias + d_post)
        return H_res, H_pre, H_post

    def width_mix(self, X):
        """Mix streams and narrow the sub-layer input: [..., n, D] -> (X_mix, layer_in)."""
        H_res, H_pre, H_post = self._coeffs(X)
        # X_mix[..., i, d] = sum_j H_res[..., i, j] * X[..., j, d]
        X_mix = torch.matmul(H_res, X)
        layer_in = (H_pre.unsqueeze(-1) * X).sum(dim=-2)
        return X_mix, layer_in, H_post

    def depth_merge(self, X_mix, layer_out, H_post):
        """Return sub-layer output [..., D] to n streams [..., n, D]."""
        return X_mix + H_post.unsqueeze(-1) * layer_out.unsqueeze(-2)


def _gated_delta_chunk_wy(q, k, v, alpha, beta, S0=None, chunk_size=32):
    """Chunkwise parallel Gated Delta Rule (WY form).

    q, k, v: [B, H, T, dh] (q, k already L2-normalized)
    alpha, beta: [B, H, T] in (0, 1)
    S0: optional initial state [B, H, dh, dh]
    Returns: (Y [B, H, T, dh], S_last [B, H, dh, dh])
    """
    B, H, T, dh = q.shape
    dev = q.device
    orig_dtype = q.dtype

    C = min(chunk_size, T)
    n_chunks = (T + C - 1) // C
    pad = n_chunks * C - T
    if pad:
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
        # Padding tokens have alpha=1, beta=0 -> state unchanged
        alpha = F.pad(alpha, (0, pad), value=1.0)
        beta = F.pad(beta, (0, pad), value=0.0)

    # Reshape to [B, H, n_chunks, C, ...] in float32 for the exact triangular solve
    qf = q.float().view(B, H, n_chunks, C, dh)
    kf = k.float().view(B, H, n_chunks, C, dh)
    vf = v.float().view(B, H, n_chunks, C, dh)
    af = alpha.float().view(B, H, n_chunks, C)
    bf = beta.float().view(B, H, n_chunks, C)

    log_a = torch.log(af.clamp_min(1e-6))
    cum_log = torch.cumsum(log_a, dim=-1)  # [B, H, n_chunks, C]
    gamma = torch.exp(cum_log)

    idx = torch.arange(C, device=dev)
    causal_ge = idx[:, None] >= idx[None, :]
    causal_gt = idx[:, None] > idx[None, :]

    # gamma_i / gamma_j for i >= j (log_a <= 0 -> diff <= 0 -> no exp overflow)
    log_diff = cum_log.unsqueeze(-1) - cum_log.unsqueeze(-2)
    decay_ge = torch.where(causal_ge, log_diff, torch.tensor(float("-inf"), device=dev)).exp()
    decay_gt = torch.where(causal_gt, log_diff, torch.tensor(float("-inf"), device=dev)).exp()

    kk = torch.matmul(kf, kf.transpose(-1, -2))  # [B, H, n_chunks, C, C]
    qk = torch.matmul(qf, kf.transpose(-1, -2))

    M = decay_gt * (bf.unsqueeze(-1) * kk)
    eye = torch.eye(C, device=dev, dtype=torch.float32)
    I_plus_M = eye + M

    rhs_w = (bf * gamma).unsqueeze(-1) * kf
    rhs_u = bf.unsqueeze(-1) * vf
    W = torch.linalg.solve_triangular(I_plus_M, rhs_w, upper=False, unitriangular=True)
    U = torch.linalg.solve_triangular(I_plus_M, rhs_u, upper=False, unitriangular=True)

    A = decay_ge * qk  # [B, H, n_chunks, C, C]
    S = (torch.zeros(B, H, dh, dh, device=dev, dtype=torch.float32)
         if S0 is None else S0.float())

    ys = []
    for c in range(n_chunks):
        Wc = W[:, :, c]          # [B, H, C, dh]
        Uc = U[:, :, c]          # [B, H, C, dh]
        qc = qf[:, :, c]         # [B, H, C, dh]
        kc = kf[:, :, c]         # [B, H, C, dh]
        gc = gamma[:, :, c]      # [B, H, C]
        Ac = A[:, :, c]          # [B, H, C, C]

        # U_tilde = U - W @ S^T
        U_tilde = Uc - torch.matmul(Wc, S.transpose(-1, -2))
        # Y_c = gamma * (Q @ S^T) + A @ U_tilde
        yc = gc.unsqueeze(-1) * torch.matmul(qc, S.transpose(-1, -2)) + torch.matmul(Ac, U_tilde)
        ys.append(yc)

        # State carry to chunk end
        g_end = gc[:, :, -1:]                           # [B, H, 1]
        # Ratio g_end/gc[t] = Π_{s>t} a_s via log-space: gc routinely
        # underflows 1e-6 under mild decay (0.65^32), so a clamped
        # division corrupts the carry (measured 2026-12-08: 2e-1 errors).
        # exp() flushes tiny ratios to 0, which is the correct value.
        clc = cum_log[:, :, c]                          # [B, H, C]
        ratio = (clc[:, :, -1:] - clc).exp().unsqueeze(-1)
        k_scaled = ratio * kc
        S = g_end.unsqueeze(-1) * S + torch.matmul(U_tilde.transpose(-1, -2), k_scaled)

    Y = torch.cat(ys, dim=2)[:, :, :T].to(orig_dtype)
    return Y, S.to(orig_dtype)


class GatedDeltaMixer(nn.Module):
    """Multi-Head Gated Delta Recurrence (S_t in R^{H x dh x dh})."""

    def __init__(self, d, heads=8):
        super().__init__()
        assert d % heads == 0
        self.heads = heads
        self.dh = d // heads
        self.Wqkv = nn.Linear(d, 3 * d, bias=False)
        self.Wab = nn.Linear(d, 2 * heads, bias=True)
        self.Wg = nn.Linear(d, d, bias=False)
        self.Wo = nn.Linear(d, d, bias=False)
        self.head_norm = RMSNorm(self.dh)

        for lin in (self.Wqkv, self.Wab, self.Wg, self.Wo):
            nn.init.normal_(lin.weight, std=0.02)

        # Distinct time horizons across heads
        with torch.no_grad():
            alpha_biases = torch.linspace(1.2, 4.2, heads)
            beta_biases = torch.full((heads,), -1.5)
            self.Wab.bias.copy_(torch.cat([alpha_biases, beta_biases]))

    def _project(self, hn):
        # hn: [..., D]
        lead = hn.shape[:-1]
        q, k, v = self.Wqkv(hn).chunk(3, dim=-1)
        q = F.normalize(q.view(*lead, self.heads, self.dh), p=2, dim=-1, eps=1e-6)
        k = F.normalize(k.view(*lead, self.heads, self.dh), p=2, dim=-1, eps=1e-6)
        v = v.view(*lead, self.heads, self.dh)
        ab = self.Wab(hn)
        a_log, b_log = ab.chunk(2, dim=-1)
        alpha = torch.sigmoid(a_log)
        beta = torch.sigmoid(b_log)
        g = F.silu(self.Wg(hn))
        return q, k, v, alpha, beta, g

    def forward(self, hn, S0=None):
        B, T, D = hn.shape
        q, k, v, alpha, beta, g = self._project(hn)
        q = q.transpose(1, 2)          # [B, H, T, dh]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        alpha = alpha.transpose(1, 2)  # [B, H, T]
        beta = beta.transpose(1, 2)

        Y, S_last = _gated_delta_chunk_wy(q, k, v, alpha, beta, S0=S0, chunk_size=32)
        Y = self.head_norm(Y).transpose(1, 2).reshape(B, T, D)
        return self.Wo(g * Y), S_last

    def forward_step_inplace(self, hn, S):
        """1 token [B, D], S [B, H, dh, dh] updated in place (CUDA-graph safe)."""
        B, D = hn.shape
        q, k, v, alpha, beta, g = self._project(hn)
        # S <- alpha * S + beta * (v - alpha * (S @ k)) @ k^T
        S.mul_(alpha[..., None, None])
        v_hat = torch.matmul(S, k.unsqueeze(-1)).squeeze(-1)
        delta = beta.unsqueeze(-1) * (v - v_hat)
        S.add_(delta.unsqueeze(-1) * k.unsqueeze(-2))
        y = torch.matmul(S, q.unsqueeze(-1)).squeeze(-1)
        y = self.head_norm(y).reshape(B, D)
        return self.Wo(g * y)

    def forward_chunk_inplace(self, hn, S):
        """Small chunk [B, K, D] (K=2..8 for verify graphs), S in-place."""
        B, K, D = hn.shape
        q, k, v, alpha, beta, g = self._project(hn)
        ys = []
        for t in range(K):
            qt, kt, vt = q[:, t], k[:, t], v[:, t]
            at, bt = alpha[:, t], beta[:, t]
            S.mul_(at[..., None, None])
            v_hat = torch.matmul(S, kt.unsqueeze(-1)).squeeze(-1)
            delta = bt.unsqueeze(-1) * (vt - v_hat)
            S.add_(delta.unsqueeze(-1) * kt.unsqueeze(-2))
            yt = torch.matmul(S, qt.unsqueeze(-1)).squeeze(-1)
            ys.append(self.head_norm(yt).reshape(B, D))
        Y = torch.stack(ys, dim=1)
        return self.Wo(g * Y)


def model_from_ckpt(ckpt_path, map_location="cpu"):
    """Build the right model class from ckpt cfg and load weights.

    Tolerates upgrade gaps: missing Wf/Wi biases (forget-bias arch change)
    and missing loop_* keys (pre-LoopCore-2 ckpts: fresh adapter).
    Anything else missing/unexpected raises.
    Returns (model.eval() ON map_location, ckpt_dict).

    map_location does BOTH jobs: where torch.load puts the tensors and where
    the module ends up. It used to only do the first, so every caller had to
    remember a second model.to(device) - and anything that inspects the device
    (apply_dtype("auto"), model_device) then saw a CPU model and silently
    picked the wrong optimisation.
    """
    try:  # plain tensors/dicts/ints load without running pickle code (release files)
        ck = torch.load(ckpt_path, map_location=map_location, weights_only=True)
    except Exception:  # older training ckpts carry objects weights_only refuses
        ck = torch.load(ckpt_path, map_location=map_location, weights_only=False)
    cfg = ck.get("cfg", (12000, 640, 16))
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
    allowed |= {k for k in missing if "loop_" in k}  # pre-loop ckpts: fresh adapter
    allowed |= {k for k in missing if ".pvg_" in k or "pv_" in k}  # pre-PVG ckpts: fresh zeros
    allowed |= {k for k in missing if k.startswith("mem.")}  # pre-mem ckpts: slot stays None
    allowed |= {k for k in missing if ".a1_" in k}  # pre-A1 ckpts: fresh zeros
    allowed |= {k for k in missing if ".b1_hard" in k}  # pre-B1 ckpts: fresh soft
    if (missing - allowed) or unexpected:
        raise RuntimeError(
            f"ckpt/model mismatch: missing={sorted(missing - allowed)[:5]} "
            f"unexpected={sorted(unexpected)[:5]}")
    gate_gap = {k for k in allowed if "loop_" not in k}
    if gate_gap:
        print(f"note: {len(gate_gap)} new gate biases start fresh (forget-bias upgrade)")
    if any("loop_" in k for k in allowed):
        print("note: loop adapter starts fresh (ckpt predates LoopCore-2)")
    model.load_state_dict(ck["sd"], strict=False)
    model.tokenizer_json = ck.get("tokenizer_json")  # release files embed their tokenizer
    _tok_rec = ck.get("tok") or (ck.get("sched") or {}).get("tok")  # sft/rft vs train_torch
    model.ckpt_tok = os.path.basename(_tok_rec) if _tok_rec else None  # P0 lineage guard
    if isinstance(map_location, (str, torch.device)):
        model.to(map_location)   # see the docstring: map_location is the real target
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
              # step kept, optimizer dropped: resume mid-schedule with fresh
              # moments (run a warmup) or reset --steps.
              "step": int(ck.get("step", 0)),
              "tokenizer_json": ck.get("tokenizer_json"),
              "surgery_from": v1_ckpt_path}
    if out_path:
        torch.save(new_ck, out_path)
    print(f"surgery: copied {copied} tensors from {v1_ckpt_path} (step {new_ck['step']})")
    return new_ck
