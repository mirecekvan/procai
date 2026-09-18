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
