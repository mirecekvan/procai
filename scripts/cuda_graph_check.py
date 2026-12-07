"""CUDA-graph capture of the static decode step: prove + time it.

  .venv/bin/python scripts/cuda_graph_check.py   (GPU, ~2 min)

Proves: (a) capture succeeds on the real forward_step_static path,
(b) replay matches eager static token-for-token (30 greedy steps),
(c) replay step time vs eager.
"""
import sys
import time

import torch

sys.path.insert(0, "src")
from procai.bpe import resolve_tokenizer
from procai.torch_model import model_from_ckpt

assert torch.cuda.is_available(), "needs CUDA"
DEV = "cuda"
m, _ = model_from_ckpt("release/procai_v3_1_fp32.pt", map_location=DEV)
tok = resolve_tokenizer(m, "checkpoints/bpe_v3_12000_digits.json")
m.eval()
P = "What is 27 + 35? Answer:"
ids = tok.encode(P)
with torch.no_grad():
    elg, es = m.prefill(torch.tensor([ids], device=DEV))
    # --- eager static reference: 30 greedy steps from staticized state
    ss_ref = m.staticize_states(es)
    out_ref = torch.empty(1, m.E.weight.shape[0], device=DEV)
    ref_toks, nxt = [], int(elg[0].argmax())
    t0 = time.time()
    for _ in range(30):
        ii = torch.tensor([nxt], device=DEV)
        m.forward_step_static(ii, ss_ref, out_ref)
        nxt = int(out_ref[0].argmax())
        ref_toks.append(nxt)
    t_eager = (time.time() - t0) / 30 * 1000
    # --- capture: static input buffer + static states + static out
    ss = m.staticize_states(es)
    ids_buf = torch.tensor([ref_toks[0]], device=DEV)  # device buffer, copied into
    out = torch.empty_like(out_ref)
    # warmup (caches, autotune) outside capture
    for _ in range(5):
        m.forward_step_static(ids_buf, ss, out)
    ss = m.staticize_states(es)  # reset to prefill state after warmup
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        m.forward_step_static(ids_buf, ss, out)
    # --- replay 30 steps, sampling outside the graph
    got, nxt = [], int(elg[0].argmax())
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(30):
        ids_buf.copy_(torch.tensor([nxt], device=DEV))
        g.replay()
        nxt = int(out[0].argmax())
        got.append(nxt)
    torch.cuda.synchronize()
    t_graph = (time.time() - t0) / 30 * 1000
    agree = sum(a == b for a, b in zip(ref_toks, got))
    print(f"capture OK; agree={agree}/30; eager-static={t_eager:.2f}ms "
          f"graph-replay={t_graph:.2f}ms (x{t_eager / t_graph:.2f})")
    assert agree == 30, "graph replay diverged from eager static"
    print("CUDA GRAPH PASS")
