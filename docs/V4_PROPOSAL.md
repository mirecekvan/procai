# ProcAI v4: external design proposal (received 2026-12-07, UNREVIEWED at intake)

Source: external design consultation (4 pasted texts), transcribed 1:1
including code. Status: UNPROVEN - read together with `docs/V4_REVIEW.md`
(findings a-z), which blocks implementation until resolved. Nothing in
this file runs; implementation is post-launch work gated on that review.

Note on the proposal's evolution: the first text still proposed a shared
looped core (3-4 passes, LoopedCore). After reading `ideas.md` (kills
#17/#19) the author withdrew it and replaced it with multi-stream
Hyper-Connections. Below is the final version (mHC); the loop variant
is recorded only as rejected.

## Goals (5 points from the brief)

- The model keeps important facts from much longer text. It used to
  forget details after about one page; now it recalls names or numbers
  from the very start of a long prompt.
- During harder reasoning it can park intermediate results aside without
  overwriting the rest of the context. It handles counting and tasks
  that need several steps in a row better.
- It learns logic and memory use naturally from day one of training
  instead of having them glued onto a finished base later. It is more
  accurate overall because of it.
- It better estimates when it is sure of an answer and when it is just
  guessing. It neither invents nonsense nor pointlessly refuses
  questions it really knows.
- Despite the larger memory capacity it stays as fast and light on
  the same machine as the previous version.

## Architecture (4 pillars, ~95M -> ~102M parameters)

### 1. End of the 512-token cliff (Multi-Head Gated Delta instead of 1D PGLR)

In v3.1 every PGLR block carries a single 640-element vector h_t, into
which new tokens are added through scalar gates. Once the context
passes the window of the two SWA-512 layers, older facts in that single
vector get overwritten by noise and exact recall falls to 0/10.
Replacing it with 8 matrix memories of 80x80 in each of the 14 delta
blocks raises state capacity from 640 numbers to 51,200 numbers per
layer, 80x. The delta rule additionally subtracts the value already
stored under a key before writing, and L2 normalization of keys and
queries keeps records from interfering. In practice the model keeps
names, numbers and variable definitions across thousands of tokens
instead of 512, while per-stream state at generation grows only to
~4.1 MB. The price is a somewhat slower training step from solving
32x32 triangular systems per chunk.

### 2. Multi-step reasoning without overwriting context (4-stream mHC flow)

Vertical loops in experiments #17 and #19 failed because on the second
pass through the same 640-dim residual stream the layers overwrote
each other's intermediates and gate g1 fell to 0.09. Widening the bus
to 4 parallel streams (4x640) gives the model separate channels for
local language context and running intermediates across all 16 blocks.
Block interiors (delta heads and SwiGLU MLP) stay at width 640, so
neither weight matrices nor inference state grow. The Sinkhorn
projection keeps the mixing matrices doubly stochastic, which prevents
gradient explosion or decay even when training with Muon. For R2L
arithmetic, variable tracking in code and step chaining in GSM8K this
replaces the missing depth that looping failed to deliver.

### 3. Higher base accuracy without domain-shift tax (curriculum from step 0)

The biggest jumps in v3.1 (18 to 36/53 tasks and 9 to 252/400 in
arithmetic) came from data format and prompt masking -(id+1), not
optimizer tweaks. But when these tasks are glued on after 120 thousand
steps of clean pretraining, or even over a frozen trunk like in
S3-tiny, the memory layers never learn to divide the work naturally.
Deploying a mix of 80 % natural text and code with 20 % synthetic
curriculum (gapped recall past 512 tokens, R2L column arithmetic,
LEDGER steps) from the very start lets delta heads specialize in
different time horizons. This removes the quality drop when moving
from pretraining to SFT and raises base success on word problems
toward the 20 to 30 % band where RL starts to make sense.

### 4. Refusal backed by confidence estimates instead of blind phrases
### (calibration head and Twin pairs)

In v3.2 RC, 117 teacher examples taught the model only to say "don't
know" flatly, so ABS-K3 recall fell to 0.12 and twin-acc to 0/50.
A standalone calibration head conf_head trained on contrastive Twin
pairs (same question, swapped entity or number) and on the model's own
greedy answers separates sentence-forming ability from actual factual
knowledge. The model can then tell a known fact from a planted one,
and this scoring signal also unlocks state branching in
branch_select.py and path filtering in rft.py --rift, which had
nothing to select the better branch by without a reliable confidence
estimate.

### 5. Full speed of the existing engine from the first run

Changes in muon.py and sample.py keep the new architecture from
getting stuck in slow eager mode. Taking the Hyper-Connections mixing
matrices and the calibration head out of the Newton-Schulz
orthogonalization in split_params preserves stable Muon convergence
on the main projections. The embed_step and unembed_step wrappers let
the whole 4-stream pass be captured into gsample and fgsample CUDA
graphs and run parallel B=128 generation for RFT at the same
throughput as v3.1.

## Budget (d=640, layers=16, RTX 3070 8 GB)

- Configuration: 14x GatedDeltaBlock (heads=8, dh=80) + 2x HybridBlock
  (attn_at=(5, 11), window=512) + n_streams=4 (Manifold-Constrained
  Hyper-Connections) + conf_head.
- Parameter count: ~102M (fits 8 GB VRAM in bf16 + Muon/AdamW with
  batch room for T=1024/2048).
- Inference state size (B=1, bf16):
  - 14 delta matrices (8 x 80 x 80): 1.43 MB
  - 2 SWA-512 KV rings (8 x 512 x 80 x 2): 2.62 MB
  - Conv buffers: 0.05 MB
  - Total ~4.1 MB per stream (~525 MB at B=128).

## Integration notes (from the proposal, UNVERIFIED)

- `torch_model.py`: staticize_states is claimed to automatically fold
  any flat tensor dict ({"conv": ..., "S": ...}) into static buffers.
- `muon.py`: split_params sends every 2D parameter except E., U. and
  loop_ to Muon; the small HC matrices (4x4) and the 1D conf_head
  output (1x640) must go to AdamW.
- `sample.py`: graphed_sampler_for and fused_gsample_for manually
  unroll x = model.E(ids_buf) -> blocks -> model.unembed(model.nout(x));
  thin embed_step / unembed_step wrappers on ProcLM let the
  multi-stream ProcLMv4 ([B, n_streams, D]) run in gsample and
  fgsample without any branching.

## Reference code (transcribed from chat 1:1, NEVER RAN, see V4_REVIEW)

Below is the complete implementation from the proposal, comments
translated, code untouched except two flagged spots. Mandatory
reading first: `docs/V4_REVIEW.md` (findings a-z including one
duplicated forward method and unproven speed claims).

```python
# --- Add to src/procai/torch_model.py ---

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
        k_scaled = (g_end / gc.clamp_min(1e-6)).unsqueeze(-1) * kc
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
```

(The block classes `GatedDeltaBlock`, `HybridStreamBlock` and `ProcLMv4`
follow below in full, translated comments only - code untouched except
the two flagged spots.)


```python
class GatedDeltaBlock(nn.Module):
    """ProcAI v4 recurrent block: mHC (4 streams) + Conv1d + GatedDeltaMixer + SwiGLU MLP."""

    def __init__(self, d, mlp, k=4, heads=8, n_streams=4):
        super().__init__()
        self.d = d
        self.n_streams = n_streams
        self.hc_mix = HyperConnections(d, n_streams)
        self.hc_mlp = HyperConnections(d, n_streams)
        self.n1, self.n2, self.n4 = RMSNorm(d), RMSNorm(d), RMSNorm(d)
        self.conv = nn.Conv1d(d, d, k, groups=d, padding=k - 1)
        self.delta = GatedDeltaMixer(d, heads=heads)
        self.Wv = nn.Linear(d, d, bias=False)
        self.W1 = nn.Linear(d, mlp, bias=False)
        self.W2 = nn.Linear(mlp, d, bias=False)

        for lin in (self.Wv, self.W1, self.W2):
            nn.init.normal_(lin.weight, std=0.02)
        nn.init.normal_(self.conv.weight, std=0.05)
        nn.init.zeros_(self.conv.bias)

    def _conv_seq(self, x):
        B, T, D = x.shape
        return x + self.conv(self.n1(x).transpose(1, 2))[:, :, :T].transpose(1, 2) * 0.5

    def _conv_step(self, x, conv_buf):
        xn = self.n1(x)
        w = torch.cat([conv_buf, xn.unsqueeze(1)], dim=1)
        Wt = self.conv.weight.to(x.dtype).squeeze(1).transpose(0, 1)
        c = (w * Wt).sum(1)
        if self.conv.bias is not None:
            c = c + self.conv.bias.to(x.dtype)
        return x + c * 0.5, w[:, 1:, :]

    def forward(self, X):
        # X: [B, T, n_streams, D]
        X_mix, x_in, H_post = self.hc_mix.width_mix(X)
        h = self._conv_seq(x_in)
        y, _ = self.delta(self.n2(h), S0=None)
        X = self.hc_mix.depth_merge(X_mix, h + self.Wv(y) - x_in, H_post)

        X_mlp, m_in, H_post2 = self.hc_mlp.width_mix(X)
        mlp_out = self.W2(F.silu(self.W1(self.n4(m_in))))
        return self.hc_mlp.depth_merge(X_mlp, mlp_out, H_post2)

    def init_state(self, B, device=None, dtype=None):
        kw = {} if device is None else {"device": device}
        dt = dtype or self.n1.w.dtype
        return {
            "conv": torch.zeros(B, self.conv.kernel_size[0] - 1, self.d, dtype=dt, **kw),
            "S": torch.zeros(B, self.delta.heads, self.delta.dh, self.delta.dh, dtype=dt, **kw),
        }

    def init_static_state(self, B, device=None, dtype=None):
        return self.init_state(B, device=device, dtype=dtype)

    def forward_step(self, X, st):
        if st is None:
            st = self.init_state(X.shape[0], device=X.device, dtype=X.dtype)
        X_mix, x_in, H_post = self.hc_mix.width_mix(X)
        h, next_conv = self._conv_step(x_in, st["conv"].to(dtype=X.dtype, device=X.device))
        S_next = st["S"].to(dtype=X.dtype, device=X.device).clone()
        y = self.delta.forward_step_inplace(self.n2(h), S_next)
        X = self.hc_mix.depth_merge(X_mix, h + self.Wv(y) - x_in, H_post)

        X_mlp, m_in, H_post2 = self.hc_mlp.width_mix(X)
        mlp_out = self.W2(F.silu(self.W1(self.n4(m_in))))
        out = self.hc_mlp.depth_merge(X_mlp, mlp_out, H_post2)
        return out, {"conv": next_conv.detach(), "S": S_next.detach()}

    def forward_step_static(self, X, st):
        X_mix, x_in, H_post = self.hc_mix.width_mix(X)
        h, next_conv = self._conv_step(x_in, st["conv"])
        y = self.delta.forward_step_inplace(self.n2(h), st["S"])
        X = self.hc_mix.depth_merge(X_mix, h + self.Wv(y) - x_in, H_post)

        X_mlp, m_in, H_post2 = self.hc_mlp.width_mix(X)
        mlp_out = self.W2(F.silu(self.W1(self.n4(m_in))))
        st["conv"].copy_(next_conv)
        return self.hc_mlp.depth_merge(X_mlp, mlp_out, H_post2)

    def forward_chunk(self, X, st=None):
        B, T, _, D = X.shape
        if st is None:
            st = self.init_state(B, device=X.device, dtype=X.dtype)
        X_mix, x_in, H_post = self.hc_mix.width_mix(X)
        xn = self.n1(x_in)
        kk = self.conv.kernel_size[0]
        w = torch.cat([st["conv"].to(dtype=X.dtype, device=X.device), xn], dim=1)
        c = F.conv1d(w.transpose(1, 2), self.conv.weight.to(X.dtype),
                     self.conv.bias.to(X.dtype) if self.conv.bias is not None else None,
                     groups=self.conv.groups)
        h = x_in + c.transpose(1, 2) * 0.5
        y, S_next = self.delta(self.n2(h), S0=st["S"].to(dtype=X.dtype, device=X.device))
        X = self.hc_mix.depth_merge(X_mix, h + self.Wv(y) - x_in, H_post)

        X_mlp, m_in, H_post2 = self.hc_mlp.width_mix(X)
        mlp_out = self.W2(F.silu(self.W1(self.n4(m_in))))
        out = self.hc_mlp.depth_merge(X_mlp, mlp_out, H_post2)
        keep = w[:, -(kk - 1):, :] if kk > 1 else w[:, 0:0, :]
        return out, {"conv": keep.detach(), "S": S_next.detach()}

    def forward_chunk_static(self, X, st):
        X_mix, x_in, H_post = self.hc_mix.width_mix(X)
        xn = self.n1(x_in)
        kk = self.conv.kernel_size[0]
        w = torch.cat([st["conv"], xn], dim=1)
        c = F.conv1d(w.transpose(1, 2), self.conv.weight, self.conv.bias,
                     groups=self.conv.groups)
        h = x_in + c.transpose(1, 2) * 0.5
        y = self.delta.forward_chunk_inplace(self.n2(h), st["S"])
        # NOTE (review item 5): original paste read hc_mlp here; corrected
        # to hc_mix to match every other mixer merge - verify against the
        # original paste before implementing.
        X = self.hc_mix.depth_merge(X_mix, h + self.Wv(y) - x_in, H_post)

        X_mlp, m_in, H_post2 = self.hc_mlp.width_mix(X)
        mlp_out = self.W2(F.silu(self.W1(self.n4(m_in))))
        if kk > 1:
            st["conv"].copy_(w[:, -(kk - 1):, :])
        return self.hc_mlp.depth_merge(X_mlp, mlp_out, H_post2)


class HybridStreamBlock(HybridBlock):
    """SlidingWindowAttn wrapped in mHC streams [..., n_streams, D]."""

    def __init__(self, d, mlp, k=4, heads=8, window=512, n_streams=4):
        super().__init__(d, mlp, k=k, heads=heads, window=window)
        self.hc_mix = HyperConnections(d, n_streams)
        self.hc_mlp = HyperConnections(d, n_streams)

    def forward(self, X):
        # NOTE (review item 4): original paste computed
        # y_in = super().forward(x_in) and discarded it, then recomputed
        # everything manually (2x training cost). Removed here.
        X_mix, x_in, H_post = self.hc_mix.width_mix(X)
        B, T, D = x_in.shape
        h = x_in + self.conv(self.n1(x_in).transpose(1, 2))[:, :, :T].transpose(1, 2) * 0.5
        y = self.attn(self.n2(h))
        X = self.hc_mix.depth_merge(X_mix, h + self.Wv(y) - x_in, H_post)

        X_mlp, m_in, H_post2 = self.hc_mlp.width_mix(X)
        mlp_out = self.W2(F.silu(self.W1(self.n4(m_in))))
        return self.hc_mlp.depth_merge(X_mlp, mlp_out, H_post2)

    def forward_step(self, X, st):
        X_mix, x_in, H_post = self.hc_mix.width_mix(X)
        if st is None:
            st = self.init_state(x_in.shape[0], device=x_in.device, dtype=x_in.dtype)
        xn = self.n1(x_in)
        w = torch.cat([st["conv"].to(dtype=x_in.dtype, device=x_in.device), xn.unsqueeze(1)], dim=1)
        Wt = self.conv.weight.to(x_in.dtype).squeeze(1).transpose(0, 1)
        c = (w * Wt).sum(1) + (self.conv.bias.to(x_in.dtype) if self.conv.bias is not None else 0.0)
        h = x_in + c * 0.5
        y, kv = self.attn.forward_step(self.n2(h), st["kv"])
        X = self.hc_mix.depth_merge(X_mix, h + self.Wv(y) - x_in, H_post)

        X_mlp, m_in, H_post2 = self.hc_mlp.width_mix(X)
        mlp_out = self.W2(F.silu(self.W1(self.n4(m_in))))
        out = self.hc_mlp.depth_merge(X_mlp, mlp_out, H_post2)
        return out, {"conv": w[:, 1:, :].detach(), "kv": kv}

    def forward_step_static(self, X, st, full=False):
        X_mix, x_in, H_post = self.hc_mix.width_mix(X)
        xn = self.n1(x_in)
        w = torch.cat([st["conv"], xn.unsqueeze(1)], dim=1)
        Wt = self.conv.weight.squeeze(1).transpose(0, 1)
        c = (w * Wt).sum(1)
        if self.conv.bias is not None:
            c = c + self.conv.bias
        h = x_in + c * 0.5
        y = self.attn.forward_step_static(self.n2(h), st["kv"], full)
        X = self.hc_mix.depth_merge(X_mix, h + self.Wv(y) - x_in, H_post)

        X_mlp, m_in, H_post2 = self.hc_mlp.width_mix(X)
        mlp_out = self.W2(F.silu(self.W1(self.n4(m_in))))
        st["conv"].copy_(w[:, 1:, :])
        return self.hc_mlp.depth_merge(X_mlp, mlp_out, H_post2)

    def forward_chunk(self, X, st=None):
        B, T, _, D = X.shape
        if st is None:
            st = self.init_state(B, device=X.device, dtype=X.dtype)
        X_mix, x_in, H_post = self.hc_mix.width_mix(X)
        xn = self.n1(x_in)
        kk = self.conv.kernel_size[0]
        w = torch.cat([st["conv"].to(dtype=X.dtype, device=X.device), xn], dim=1)
        c = F.conv1d(w.transpose(1, 2), self.conv.weight.to(X.dtype),
                     self.conv.bias.to(X.dtype) if self.conv.bias is not None else None,
                     groups=self.conv.groups)
        h = x_in + c.transpose(1, 2) * 0.5
        y, kv = self.attn.forward_chunk(self.n2(h), st["kv"])
        X = self.hc_mix.depth_merge(X_mix, h + self.Wv(y) - x_in, H_post)

        X_mlp, m_in, H_post2 = self.hc_mlp.width_mix(X)
        mlp_out = self.W2(F.silu(self.W1(self.n4(m_in))))
        out = self.hc_mlp.depth_merge(X_mlp, mlp_out, H_post2)
        keep = w[:, -(kk - 1):, :] if kk > 1 else w[:, 0:0, :]
        return out, {"conv": keep.detach(), "kv": kv}

    def forward_chunk_static(self, X, st):
        X_mix, x_in, H_post = self.hc_mix.width_mix(X)
        xn = self.n1(x_in)
        kk = self.conv.kernel_size[0]
        w = torch.cat([st["conv"], xn], dim=1)
        c = F.conv1d(w.transpose(1, 2), self.conv.weight, self.conv.bias,
                     groups=self.conv.groups)
        h = x_in + c.transpose(1, 2) * 0.5
        y = self.attn.forward_chunk_static(self.n2(h), st["kv"])
        X = self.hc_mix.depth_merge(X_mix, h + self.Wv(y) - x_in, H_post)

        X_mlp, m_in, H_post2 = self.hc_mlp.width_mix(X)
        mlp_out = self.W2(F.silu(self.W1(self.n4(m_in))))
        if kk > 1:
            st["conv"].copy_(w[:, -(kk - 1):, :])
        return self.hc_mlp.depth_merge(X_mlp, mlp_out, H_post2)


class ProcLMv4(ProcLM):
    """ProcAI v4: Multi-Head Gated Delta + SWA-512 + 4-stream mHC + Confidence Head."""

    def __init__(self, vocab, d=640, layers=16, mlp=None, k=4,
                 attn_at=(5, 11), heads=8, window=512, n_streams=4,
                 tie=False, ckpt_blocks=False):
        nn.Module.__init__(self)
        self.cfg_extra = {
            "v4": True, "hybrid": True, "attn_at": tuple(attn_at),
            "heads": heads, "window": window, "n_streams": n_streams, "tie": tie,
        }
        self.tie = tie
        self.ckpt_blocks = ckpt_blocks
        self.n_streams = n_streams

        self.E = nn.Embedding(vocab, d)
        nn.init.normal_(self.E.weight, std=0.05)

        # Input expansion [..., D] -> [..., n_streams, D] and output collapse
        self.hc_out_weights = nn.Parameter(torch.tensor([1.0] + [0.0] * (n_streams - 1)))

        attn_set = set(attn_at)
        self.blocks = nn.ModuleList([
            HybridStreamBlock(d, mlp or 4 * d, k=k, heads=heads, window=window, n_streams=n_streams)
            if i in attn_set else
            GatedDeltaBlock(d, mlp or 4 * d, k=k, heads=heads, n_streams=n_streams)
            for i in range(layers)
        ])
        self.nout = RMSNorm(d)
        if tie:
            self.U = None
        else:
            self.U = nn.Linear(d, vocab, bias=False)
            nn.init.normal_(self.U.weight, std=0.02)

        # Confidence head (trained against Twin pairs / rollout success)
        self.conf_head = nn.Linear(d, 1, bias=True)
        nn.init.zeros_(self.conf_head.weight)
        nn.init.zeros_(self.conf_head.bias)

    def embed_step(self, ids):
        x = self.E(ids)  # [..., D]
        return x.unsqueeze(-2).expand(*x.shape[:-1], self.n_streams, x.shape[-1]).contiguous()

    def _collapse_streams(self, X):
        w = torch.softmax(self.hc_out_weights, dim=0)
        return self.nout((X * w.view(*([1] * (X.dim() - 2)), self.n_streams, 1)).sum(dim=-2))

    def unembed_step(self, X):
        return self.unembed(self._collapse_streams(X))

    def forward(self, ids):
        X = self.embed_step(ids)
        if self.ckpt_blocks:
            from torch.utils.checkpoint import checkpoint
            for b in self.blocks:
                X = checkpoint(b, X, use_reentrant=False)
        else:
            for b in self.blocks:
                X = b(X)
        return self.unembed(self._collapse_streams(X))

    def forward_with_conf(self, ids):
        """Returns (logits [B, T, V], conf_logits [B, T]) for calibrated-refusal training."""
        X = self.embed_step(ids)
        for b in self.blocks:
            X = b(X)
        h = self._collapse_streams(X)
        return self.unembed(h), self.conf_head(h).squeeze(-1)

    def forward_verify_static(self, ids, states, out):
        X = self.embed_step(ids)
        for b, st in zip(self.blocks, states):
            X = b.forward_chunk_static(X, st)
        out.copy_(self.unembed_step(X))
        return out

    def forward_step_static(self, ids, states, out, full=False):
        X = self.embed_step(ids)
        for b, st in zip(self.blocks, states):
            X = (b.forward_step_static(X, st, full) if isinstance(b, HybridBlock)
                 else b.forward_step_static(X, st))
        out.copy_(self.unembed_step(X))
        return out

    def forward_step(self, ids, states):
        X = self.embed_step(ids)
        new_states = []
        for b, st in zip(self.blocks, states if states is not None else [None] * len(self.blocks)):
            X, st2 = b.forward_step(X, st)
            new_states.append(st2)
        return self.unembed_step(X), new_states

    def _prefill_chunk(self, ids, states, keep_last=False):
        X = self.embed_step(ids)
        for j, b in enumerate(self.blocks):
            X, states[j] = b.forward_chunk(X, states[j])
        return (X[:, -1:] if keep_last else X), states

    def prefill(self, ids, states=None, chunk=1024, last_only=True):
        states = list(states) if states is not None else [None] * len(self.blocks)
        T = ids.shape[1]
        if chunk is None or T <= chunk:
            H, states = self._prefill_chunk(ids, states)
            return (self.unembed_step(H[:, -1]) if last_only
                    else self.unembed_step(H)), states
        if last_only:
            H = None
            for s in range(0, T, chunk):  # only the last chunk's hidden is used
                H, states = self._prefill_chunk(ids[:, s:s + chunk], states, keep_last=True)
            return self.unembed_step(H[:, -1]), states
        hs = []
        for s in range(0, T, chunk):
            H, states = self._prefill_chunk(ids[:, s:s + chunk], states)
            hs.append(H)
        return self.unembed_step(torch.cat(hs, dim=1)), states
```

muon.py / sample.py notes (from the proposal):

- `muon.py split_params`: route `hc_*` and `conf_head` to AdamW
  (keep Newton-Schulz off the 4x4 mixers and the 1x640 head).
- `sample.py`: `graphed_sampler_for` and `fused_gsample_for` gain
  `model.embed_step` / `model.unembed_step` calls (with `hasattr`
  fallback to `model.E` / `model.unembed(model.nout(x))`); add
  default `embed_step`/`unembed_step` to `ProcLM`.
- `model_from_ckpt`: add an `opts.get("v4")` branch building
  `ProcLMv4` before the hybrid branch.

Pre-pretraining smoke test (from the proposal, extended in review):

1. Path agreement (forward vs prefill vs forward_step vs
   forward_step_static): max diff < 1e-4 in fp32.
2. CUDA graph capture: `generate_stateful(..., use_compile=True)`
   runs via fgsample/gsample with no FALLBACK on stderr.
3. Backward + Muon step: 5 steps in bf16 with split_params, no NaN
   in solve_triangular or _sinkhorn_knopp. (Review: necessary, not
   sufficient - see the >=2k-step tiny stability gate.)
4. Peak VRAM at T=1024 and T=2048 for the planned micro-batch.
