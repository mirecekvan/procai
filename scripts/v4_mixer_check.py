"""V4_REVIEW gate 1: GatedDeltaMixer chunk-vs-step agreement + mHC smoke.

The WY chunkwise solver (_gated_delta_chunk_wy) and the stepwise recurrence
(forward_step_inplace) must implement the SAME math, or training and
inference diverge. Bar: maxdiff < 1e-4 in fp32 on all comparisons.

Checks:
  1. step-by-step vs chunk path (T=70: crosses 32-boundaries + padding),
     with S0=None and with random S0 (outputs AND final state).
  2. chunk-size invariance: WY with C in {1,7,16,32,64} all agree
     (associativity across chunk boundaries).
  3. HyperConnections: shapes, doubly-stochastic H_res, near-identity
     init on stream 0, backward without NaN.

Usage: .venv/bin/python scripts/v4_mixer_check.py   (CPU, seconds)
Exit 0 = all pass, 1 = any fail (message names the check).
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import torch

from procai.torch_model import (GatedDeltaMixer, HyperConnections,
                                _gated_delta_chunk_wy)

BAR = 1e-4
fails = []


def check(name, diff):
    ok = diff < BAR
    print(f"  {name}: maxdiff {diff:.3e} {'OK' if ok else 'FAIL'}", flush=True)
    if not ok:
        fails.append(name)


@torch.no_grad()
def step_path(mixer, hn, S0):
    if S0 is None:
        B, H, dh = hn.shape[0], mixer.heads, mixer.dh
        S = torch.zeros(B, H, dh, dh)
    else:
        S = S0.clone()
    outs = []
    for t in range(hn.shape[1]):
        outs.append(mixer.forward_step_inplace(hn[:, t], S))
    return torch.stack(outs, dim=1), S


def main():
    torch.manual_seed(0)
    d, heads, B, T = 64, 4, 2, 70
    mixer = GatedDeltaMixer(d, heads=heads)
    hn = torch.randn(B, T, d)

    print("1. chunk-vs-step agreement (T=70, fp32):", flush=True)
    for tag, S0 in (("S0=None", None),
                    ("S0=randn", torch.randn(B, heads, d // heads, d // heads))):
        ref_y, S_last = mixer(hn, S0=S0)
        got_y, got_S = step_path(mixer, hn, S0)
        check(f"outputs {tag}", (ref_y - got_y).abs().max().item())
        check(f"final-state {tag}", (S_last - got_S).abs().max().item())

    print("2. chunk-size invariance (C in {1,7,16,32,64}):", flush=True)
    with torch.no_grad():
        q, k, v, alpha, beta, _ = mixer._project(hn)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        alpha, beta = alpha.transpose(1, 2), beta.transpose(1, 2)
        outs = {}
        for C in (1, 7, 16, 32, 64):
            y, s = _gated_delta_chunk_wy(q, k, v, alpha, beta, S0=None,
                                         chunk_size=C)
            outs[C] = (y, s)
        base_y, base_s = outs[32]
        for C in (1, 7, 16, 64):
            check(f"Y C={C} vs C=32", (outs[C][0] - base_y).abs().max().item())
            check(f"S C={C} vs C=32", (outs[C][1] - base_s).abs().max().item())

    print("2b. strong dynamics vs independent step loop:", flush=True)
    with torch.no_grad():
        B2, H2, T2, dh2 = 2, 3, 96, 12
        q2 = torch.nn.functional.normalize(torch.randn(B2, H2, T2, dh2), p=2, dim=-1)
        k2 = torch.nn.functional.normalize(torch.randn(B2, H2, T2, dh2), p=2, dim=-1)
        v2 = torch.randn(B2, H2, T2, dh2)
        a2 = torch.rand(B2, H2, T2) * 0.5 + 0.3   # [0.3, 0.8]: gamma spans ~1e-9
        b2 = torch.rand(B2, H2, T2) * 0.5 + 0.2   # [0.2, 0.7]
        # Independent 10-line reference (the recurrence itself, no WY).
        Sref = torch.zeros(B2, H2, dh2, dh2)
        yrefs = []
        for t in range(T2):
            qt, kt, vt = q2[:, :, t], k2[:, :, t], v2[:, :, t]
            at, bt = a2[:, :, t, None, None], b2[:, :, t, None, None]
            Sref = at * Sref + bt * (vt.unsqueeze(-1) - at * (Sref @ kt.unsqueeze(-1))) @ kt.unsqueeze(-2)
            yrefs.append((Sref @ qt.unsqueeze(-1)).squeeze(-1))
        yref = torch.stack(yrefs, dim=2)
        for C in (8, 16, 32, 64, 96):
            y, s = _gated_delta_chunk_wy(q2, k2, v2, a2, b2, chunk_size=C)
            check(f"strong Y C={C} vs step loop", (y - yref).abs().max().item())
        _, s96 = _gated_delta_chunk_wy(q2, k2, v2, a2, b2, chunk_size=96)
        check("strong S C=96 vs step loop", (s96 - Sref).abs().max().item())

    print("3. HyperConnections smoke:", flush=True)
    hc = HyperConnections(d, 4)
    X = torch.randn(B, T, 4, d)
    X_mix, layer_in, H_post = hc.width_mix(X)
    assert X_mix.shape == (B, T, 4, d) and layer_in.shape == (B, T, d)
    out = hc.depth_merge(X_mix, torch.randn(B, T, d), H_post)
    assert out.shape == (B, T, 4, d)
    print("  shapes OK", flush=True)
    with torch.no_grad():
        H_res, H_pre, _ = hc._coeffs(torch.zeros(1, 4, d))
        # Sinkhorn qualitative (4 iters): 1e-3 bar, not the 1e-4 WY bar.
        for name, t in (("H_res rows sum to 1", (H_res.sum(-1) - 1).abs().max().item()),
                        ("H_res cols sum to 1", (H_res.sum(-2) - 1).abs().max().item())):
            ok = t < 1e-3
            print(f"  {name}: maxdiff {t:.3e} {'OK' if ok else 'FAIL'}", flush=True)
            if not ok:
                fails.append(name)
        init_ok = H_pre[0, 0].item() > 0.9
        print(f"  H_pre[0]={H_pre[0, 0].item():.3f} "
              f"{'OK' if init_ok else 'FAIL'}", flush=True)
        if not init_ok:
            fails.append("H_pre init")
    X_mix2, layer_in2, H_post2 = hc.width_mix(X)
    lossy = hc.depth_merge(X_mix2, layer_in2, H_post2).sum()
    lossy.backward()
    bad = [n for n, p in hc.named_parameters()
           if p.grad is None or not torch.isfinite(p.grad).all()]
    print(f"  backward finite grads: {'OK' if not bad else 'FAIL ' + str(bad)}",
          flush=True)
    if bad:
        fails.append("mHC backward")

    if fails:
        print(f"V4 MIXER CHECK: FAIL ({len(fails)}: {', '.join(fails)})", flush=True)
        sys.exit(1)
    print("V4 MIXER CHECK: PASS", flush=True)


if __name__ == "__main__":
    main()
