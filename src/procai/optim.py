"""Alternative optimizers for CPU training: Lion and Sophia-H-lite.

Lion (Chen et al. 2023): sign(momentum) update, ONE state tensor (half the
optimizer memory of AdamW), elementwise-only math (fast on CPU, no Newton-Schulz
matmuls like Muon). Typical recipe: ~10x smaller LR than AdamW, larger wd.

Sophia-H-lite (after Liu et al. 2023): diagonal-Hessian preconditioning from
gradient differences across steps (no extra backward). Heavier per step than
Lion, cheaper than Muon. Experimental.
"""
import torch


class Lion(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-4, betas=(0.9, 0.99), weight_decay=0.0):
        defaults = dict(lr=lr, betas=betas, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            b1, b2, wd, lr = (group["betas"][0], group["betas"][1],
                              group["weight_decay"], group["lr"])
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                st = self.state[p]
                if "m" not in st:
                    st["m"] = torch.zeros_like(p)
                m = st["m"]
                upd = m.mul(b1).add_(g, alpha=1.0 - b1).sign()
                m.mul_(b2).add_(g, alpha=1.0 - b2)
                if wd:
                    p.mul_(1.0 - lr * wd)
                p.add_(upd, alpha=-lr)
        return loss


class SophiaH(torch.optim.Optimizer):
    """Hessian-preconditioned SGD, lite variant.

    m = b1*m + (1-b1)*g (momentum); h = b2*h + (1-b2)*max(h, g*dg) where
    dg = g - g_prev (curvature from consecutive steps, no extra backward).
    update = clip(m / max(h, rho)) with elementwise clip to [-1, 1].
    Two states (m, h) + one previous-grad buffer.
    """

    def __init__(self, params, lr=6e-4, betas=(0.965, 0.99), rho=0.04,
                 weight_decay=0.0, max_grad_norm=1.0):
        defaults = dict(lr=lr, betas=betas, rho=rho,
                        weight_decay=weight_decay, max_grad_norm=max_grad_norm)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            b1, b2, rho, wd, clip = (group["betas"][0], group["betas"][1],
                                     group["rho"], group["weight_decay"],
                                     group["max_grad_norm"])
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                st = self.state[p]
                if "m" not in st:
                    st["m"] = torch.zeros_like(p)
                    st["h"] = torch.zeros_like(p)
                    st["g_prev"] = torch.zeros_like(p)
                m, h, gp = st["m"], st["h"], st["g_prev"]
                m.mul_(b1).add_(g, alpha=1.0 - b1)
                dg = g - gp
                h.mul_(b2).addcmul_(g, dg, value=1.0 - b2).clamp_(min=0.0)
                gp.copy_(g)
                denom = h.clamp(min=rho)
                upd = (m / denom).clamp_(-clip, clip)
                if wd:
                    p.mul_(1.0 - group["lr"] * wd)
                p.add_(upd, alpha=-group["lr"])
        return loss


def opt_state_mb(opt):
    """Total optimizer state memory in MB ( Lion ~ 1x params, AdamW ~ 2x)."""
    tot = sum(s.numel() * s.element_size()
              for g in opt.param_groups for p in g["params"]
              for s in opt.state[p].values() if torch.is_tensor(s))
    return tot / 1e6


class MuonClip(torch.optim.Optimizer):
    """Muon + update clipping (Kimi-style): scale the orthogonalized update
    so its RMS never exceeds clip_coef * RMS(weights). Curbs rare explosive
    steps. Same states as Muon (reuses its buf)."""

    def __init__(self, params, lr=0.02, momentum=0.95, ns_steps=3,
                 weight_decay=0.0, clip_coef=1.0, ns_bf16=False):
        from procai.muon import _ns_orthogonalize
        self._ns = _ns_orthogonalize
        defaults = dict(lr=lr, momentum=momentum, ns_steps=ns_steps,
                        weight_decay=weight_decay, clip_coef=clip_coef,
                        ns_bf16=ns_bf16)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            mu, ns, wd, lr = (group["momentum"], group["ns_steps"],
                              group["weight_decay"], group["lr"])
            cc, bf16 = group["clip_coef"], group.get("ns_bf16", False)
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                st = self.state[p]
                if "buf" not in st:
                    st["buf"] = torch.zeros_like(p)
                buf = st["buf"]
                buf.mul_(mu).add_(g)
                if p.dim() == 2:
                    upd = self._ns(buf, ns, use_bf16=bf16)
                    scale = cc * (p.detach().float().pow(2).mean().sqrt() /
                                  (upd.detach().float().pow(2).mean().sqrt() + 1e-12))
                    if scale < 1.0:
                        upd = upd * scale
                else:
                    upd = buf
                if wd:
                    p.mul_(1.0 - lr * wd)
                p.add_(upd, alpha=-lr)
        return loss


class ScheduleFreeAdamW(torch.optim.Optimizer):
    """Schedule-free AdamW (Defazio et al. 2024): no LR schedule. Keeps
    iterate x (=params) + average z; gradients evaluated at y=(1-b)x+b*z.
    Use prepare() before forward, finish() after backward (train loop hooks).
    Extra memory: 1x params (z) + m, v like AdamW."""

    def __init__(self, params, lr=6e-4, betas=(0.9, 0.999), weight_decay=0.01,
                 beta_it=0.9):
        defaults = dict(lr=lr, betas=betas, weight_decay=weight_decay,
                        beta_it=beta_it)
        super().__init__(params, defaults)

    @torch.no_grad()
    def prepare(self):
        for group in self.param_groups:
            b = group["beta_it"]
            for p in group["params"]:
                st = self.state[p]
                if "z" not in st:
                    st["z"] = p.detach().clone()
                    st["x_saved"] = torch.empty_like(p)
                st["x_saved"].copy_(p.data)
                p.data.mul_(1.0 - b).add_(st["z"], alpha=b)

    @torch.no_grad()
    def finish(self):
        for group in self.param_groups:
            b1, b2, wd, lr, b = (group["betas"][0], group["betas"][1],
                                 group["weight_decay"], group["lr"],
                                 group["beta_it"])
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                st = self.state[p]
                if "m" not in st:
                    st["m"] = torch.zeros_like(p)
                    st["v"] = torch.zeros_like(p)
                m, v = st["m"], st["v"]
                m.mul_(b1).add_(g, alpha=1.0 - b1)
                v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
                upd = m / (v.sqrt() + 1e-8)
                x_true = st["x_saved"]
                if wd:
                    x_true.mul_(1.0 - lr * wd)
                x_true.add_(upd, alpha=-lr)
                st["z"].add_(upd, alpha=-lr)
                p.data.copy_(x_true)

    @torch.no_grad()
    def step(self, closure=None):
        raise RuntimeError("ScheduleFreeAdamW needs prepare()/finish() hooks, not step()")


class ShampooLite(torch.optim.Optimizer):
    """Block-diagonal Shampoo, left-side only: per row-block (128) whiten
    with L^{-1/4} from G G^T (eigh, refreshed every precondition_every steps).
    Right side skipped (diagonal RMS like Adam). Cheaper than full Shampoo,
    stronger than Adam on ill-conditioned layers. Experimental."""

    def __init__(self, params, lr=6e-4, betas=(0.9, 0.999), epsilon=1e-8,
                 weight_decay=0.01, block=128, precondition_every=10):
        defaults = dict(lr=lr, betas=betas, epsilon=epsilon,
                        weight_decay=weight_decay, block=block,
                        precondition_every=precondition_every)
        super().__init__(params, defaults)
        self._step = 0

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        self._step += 1
        for group in self.param_groups:
            b1, b2, eps, wd = (group["betas"][0], group["betas"][1],
                               group["epsilon"], group["weight_decay"])
            blk, every = group["block"], group["precondition_every"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                st = self.state[p]
                if "m" not in st:
                    st["m"] = torch.zeros_like(p)
                    st["Lp"] = None
                m = st["m"]
                m.mul_(b1).add_(g, alpha=1.0 - b1)
                if p.dim() == 2 and p.shape[0] >= 64 and self._step % every == 0:
                    o, _ = p.shape
                    gg = g.float()
                    bounds = [(i * blk, min(o, (i + 1) * blk))
                              for i in range((o + blk - 1) // blk)]
                    pres = []
                    for bi, (a, z) in enumerate(bounds):
                        Gb = gg[a:z]
                        L = st.get(f"L{bi}")
                        if L is None or L.shape[0] != Gb.shape[0]:
                            L = torch.eye(Gb.shape[0], device=Gb.device) * eps
                        L = b2 * L + (1.0 - b2) * (Gb @ Gb.mT)
                        st[f"L{bi}"] = L
                        ev, Q = torch.linalg.eigh(L.double())
                        W = Q.float() @ torch.diag((ev.float() + eps) ** -0.25) @ Q.float().mT
                        pres.append(W @ m.float()[a:z])
                    # drop stale blocks from a larger past shape
                    for k in [k for k in st if k.startswith("L") and k[1:].isdigit()
                              and int(k[1:]) >= len(bounds)]:
                        del st[k]
                    pre = torch.cat(pres, dim=0).to(p.dtype)
                else:
                    rms = st.get("rms")
                    if rms is None:
                        rms = torch.zeros_like(g)
                        st["rms"] = rms
                    rms.mul_(b2).addcmul_(g, g, value=1.0 - b2)
                    pre = m / (rms.sqrt() + eps)
                if wd:
                    p.mul_(1.0 - group["lr"] * wd)
                p.add_(pre, alpha=-group["lr"])
        return loss
