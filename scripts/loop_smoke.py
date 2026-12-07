"""LoopCore-2 smoke test (CPU, tiny random ProcLMv2, no training run).

Proves on a d=64 / 4-layer model (core = blocks 1-2, both attention, mirroring
v3.1 where both SWA layers sit in the looped core):
  (a) T=1 output equals the base forward bit-for-bit at init,
  (b) T=2 runs and grads flow to core+adapter only (frozen params get no grad),
  (c) gate init mean g0 ~= sigmoid(1) ~= 0.73 (INIT OPEN),
  (d) loop params route to the Adam side of split_params + ckpt_blocks path runs.

Usage: .venv/bin/python scripts/loop_smoke.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import torch

from procai.muon import split_params
from procai.torch_model import ProcLMv2, freeze_for_loop


def main():
    torch.manual_seed(0)
    vocab, d, layers = 256, 64, 4
    PN, CE = 1, 3  # prelude=[0], core=[1,2], coda=[3]
    m = ProcLMv2(vocab, d=d, layers=layers, attn_at=(1, 2), heads=4, window=16)
    ids = torch.randint(0, vocab, (2, 16))

    # (a) T=1 == base bit-for-bit (both the direct call and the flag path)
    m.eval()
    with torch.no_grad():
        base = m(ids)
    m.init_loop(prelude_n=PN, core_end=CE, passes=1)
    with torch.no_grad():
        t1_direct = m.forward_loop(ids, passes=1)
        t1_flag = m(ids)
    d_direct = (base - t1_direct).abs().max().item()
    d_flag = (base - t1_flag).abs().max().item()
    print(f"(a) T=1 vs base: max|diff|={d_direct:.3e} direct, {d_flag:.3e} flag path, "
          f"torch.equal={torch.equal(base, t1_direct)}")
    assert torch.equal(base, t1_direct) and d_flag == 0.0, "T=1 must equal base bit-for-bit"

    # (b) T=2 runs; grads reach core+adapter (+U per spec), frozen get none
    m.init_loop(prelude_n=PN, core_end=CE, passes=2)
    tr, fr = freeze_for_loop(m, prelude_n=PN, core_end=CE)
    print(f"(b) frozen {fr} params, trainable {tr} params")
    m.train()
    m.zero_grad(set_to_none=True)
    out = m(ids)
    assert out.shape == (2, 16, vocab), out.shape
    moved = (out - base).abs().max().item()
    out.float().sum().backward()
    P = dict(m.named_parameters())
    frozen = [n for n in P if n.startswith(("E.", "nout.", "blocks.0.", "blocks.3."))
              or n == "loop_embed0"]
    must_grad = [n for n in P if n.startswith(("blocks.1.", "blocks.2.", "loop_gate"))
                 or n in ("loop_embed1", "U.weight")]
    # HybridBlock.mixer never touches n3 (pre-existing arch quirk: dead param,
    # not a loop bug), so those two legitimately see no grad.
    must_grad = [n for n in must_grad if not n.endswith(".n3.w")]
    # Mechanism params (PVG/A1) only see grad on their own forward paths
    # (forward_pvg/forward_a1); the loop path leaves them dormant by design.
    must_grad = [n for n in must_grad if ".pvg_" not in n and ".a1_" not in n]
    bad_frozen = [n for n in frozen if P[n].grad is not None]
    bad_train = [n for n in must_grad if P[n].grad is None]
    nonfinite = [n for n in must_grad
                 if P[n].grad is not None and not torch.isfinite(P[n].grad.float()).all()]
    print(f"    T=2 output moved from base by max|diff|={moved:.3e}")
    print(f"    frozen w/o grad: {len(frozen)-len(bad_frozen)}/{len(frozen)}, "
          f"core+adapter+U with grad: {len(must_grad)-len(bad_train)}/{len(must_grad)}")
    assert moved > 0, "looped output should differ from base"
    assert not bad_frozen, f"frozen params got grad: {bad_frozen}"
    assert not bad_train, f"trainable params missing grad: {bad_train}"
    assert not nonfinite, f"non-finite grads: {nonfinite}"
    assert P["loop_embed0"].requires_grad is False
    assert P["loop_embed0"].abs().max().item() == 0.0, "loop_embed0 must stay exact zeros"

    # (c) gate init ~= 0.73
    st = m.loop_stats
    g0, g1, hr = st["g0"].item(), st["g1"].item(), st["h_ratio"].item()
    n_new = P["loop_gate.weight"].numel() + P["loop_gate.bias"].numel() \
        + P["loop_embed0"].numel() + P["loop_embed1"].numel()
    print(f"(c) g0={g0:.4f} g1={g1:.4f} |h2|/|h1|={hr:.4f} (expect g0~=0.73), "
          f"new params={n_new} (expect {(2*d+1)+2*d})")
    assert abs(g0 - 0.7311) < 0.12, f"gate not INIT OPEN: g0={g0}"

    # (d) split_params: 2D gate -> Adam side; ckpt_blocks loop path runs
    mp, ap_ = split_params(m)
    assert any(p is P["loop_gate.weight"] for p in ap_), "gate weight must be Adam-side"
    assert any(p is P["loop_embed1"] for p in ap_), "loop_embed1 must be Adam-side"
    assert not any(p is P["loop_gate.weight"] for p in mp)
    print(f"(d) split: muon {sum(p.numel() for p in mp)} params, "
          f"adam {sum(p.numel() for p in ap_)} params; gate on Adam side OK")
    m2 = ProcLMv2(vocab, d=d, layers=layers, attn_at=(1, 2), heads=4, window=16,
                  ckpt_blocks=True)
    m2.init_loop(prelude_n=PN, core_end=CE, passes=2)
    m2(ids).sum().backward()
    g2 = dict(m2.named_parameters())["loop_gate.weight"].grad
    assert g2 is not None and torch.isfinite(g2.float()).all()
    print("(d) ckpt_blocks loop forward+backward OK")
    print("SMOKE PASS")


if __name__ == "__main__":
    main()
