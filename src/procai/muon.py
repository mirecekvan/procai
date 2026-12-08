"""Muon optimizer (orthogonalized momentum) + hybrid grouping with AdamW.

Muon (Moonshot/Kimi): momentum SGD where the update is orthogonalized via
Newton-Schulz iteration. Strong results on LLM hidden layers. Embeddings,
unembedding, norms and conv stay on AdamW (standard hybrid recipe).

Usage in train_torch.py: --optim muon --muon_lr 0.02
"""
import math

import torch


def _ns_orthogonalize(g, steps=3, use_bf16=False):
    """Newton-Schulz orthogonalization (~identity spectral norm). g: 2D.

    Cost is dominated by the out*out Gram (X @ X.mT). When out > in, run the
    iteration on X.mT instead (Gram in*in) and transpose back: identical math
    by associativity (X(X'X) == (XX')X), up to ~8x cheaper on MLP up-proj.
    use_bf16: iterate in bf16 tensor cores (master stays fp32). ~2x NS speed,
    VALIDATED by VAL-parity pilot before use (squares condition number).
    """
    transposed = g.shape[0] > g.shape[1]
    a, b, c = 3.4445, -4.7750, 2.0315
    X = g.mT / (g.norm() + 1e-7) if transposed else g / (g.norm() + 1e-7)
    if use_bf16:
        X = X.to(torch.bfloat16)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    X = X.float()
    return X.mT if transposed else X


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.02, momentum=0.95, ns_steps=3, weight_decay=0.0,
                 ns_bf16=False, aspect_scale=False):
        """aspect_scale: scale the update lr by sqrt(max(1, out/in)) per the
        upstream recipe (tall projections learn at full rate). Default False
        = legacy behavior; a VAL/hour A/B decides the default."""
        defaults = dict(lr=lr, momentum=momentum, ns_steps=ns_steps,
                        weight_decay=weight_decay, ns_bf16=ns_bf16,
                        aspect_scale=aspect_scale)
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
            bf16 = group.get("ns_bf16", False)
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                st = self.state[p]
                if "buf" not in st:
                    st["buf"] = torch.zeros_like(p)
                buf = st["buf"]
                buf.mul_(mu).add_(g)
                upd = _ns_orthogonalize(buf, ns, use_bf16=bf16) if p.dim() == 2 else buf
                if group.get("aspect_scale", False) and p.dim() == 2:
                    lr_eff = lr * math.sqrt(max(1.0, p.shape[0] / p.shape[1]))
                else:
                    lr_eff = lr
                if wd:
                    p.mul_(1.0 - lr * wd)
                p.add_(upd, alpha=-lr_eff)
        return loss


def split_params(model):
    """2D hidden linears -> Muon; embeddings/U/norms/conv -> AdamW.

    The LoopCore-2 adapter (incl. the 2D loop_gate) trains on AdamW."""
    muon, adam = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "loop_" in name:
            adam.append(p)
        elif p.dim() == 2 and not (name.startswith("E.") or name.startswith("U.")):
            muon.append(p)
        else:
            adam.append(p)
    return muon, adam
