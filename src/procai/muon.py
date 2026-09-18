"""Muon optimizer (orthogonalized momentum) + hybrid grouping with AdamW.

Muon (Moonshot/Kimi): momentum SGD where the update is orthogonalized via
Newton-Schulz iteration. Strong results on LLM hidden layers. Embeddings,
unembedding, norms and conv stay on AdamW (standard hybrid recipe).

Usage in train_torch.py: --optim muon --muon_lr 0.02
"""
import torch


def _ns_orthogonalize(g, steps=5):
    """Newton-Schulz orthogonalization (~identity spectral norm). g: 2D.

    Cost is dominated by the out*out Gram (X @ X.mT). When out > in, run the
    iteration on X.mT instead (Gram in*in) and transpose back: identical math
    by associativity (X(X'X) == (XX')X), up to ~8x cheaper on MLP up-proj.
    """
    transposed = g.shape[0] > g.shape[1]
    a, b, c = 3.4445, -4.7750, 2.0315
    X = g.mT / (g.norm() + 1e-7) if transposed else g / (g.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return X.mT if transposed else X


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.02, momentum=0.95, ns_steps=5, weight_decay=0.0):
        defaults = dict(lr=lr, momentum=momentum, ns_steps=ns_steps,
                        weight_decay=weight_decay)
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
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                st = self.state[p]
                if "buf" not in st:
                    st["buf"] = torch.zeros_like(p)
                buf = st["buf"]
                buf.mul_(mu).add_(g)
                upd = _ns_orthogonalize(buf, ns) if p.dim() == 2 else buf
                if wd:
                    p.mul_(1.0 - lr * wd)
                p.add_(upd, alpha=-lr)
        return loss


def split_params(model):
    """2D hidden linears -> Muon; embeddings/U/norms/conv -> AdamW."""
    muon, adam = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.dim() == 2 and not (name.startswith("E.") or name.startswith("U.")):
            muon.append(p)
        else:
            adam.append(p)
    return muon, adam
