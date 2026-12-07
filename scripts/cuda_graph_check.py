"""CUDA-graph capture of the static decode step: prove + time it.

  .venv/bin/python scripts/cuda_graph_check.py   (GPU, ~2 min)

Proves: (a) capture succeeds on the real forward_step_static path,
(b) replay matches TRUE eager greedy token-for-token (50 steps, t1..tN
alignment: the prefill logits already predict t1, both arms emit it
without stepping), (c) replay step time vs eager.
"""
import sys
import time

import torch

sys.path.insert(0, "src")
from procai.bpe import resolve_tokenizer
from procai.torch_model import model_from_ckpt

assert torch.cuda.is_available(), "needs CUDA"
DEV = "cuda"
N = 50
m, _ = model_from_ckpt("release/procai_v3_1_fp32.pt", map_location=DEV)
tok = resolve_tokenizer(m, "checkpoints/bpe_v3_12000_digits.json")
m.eval()
P = "What is 27 + 35? Answer:"
ids = tok.encode(P)
with torch.no_grad():
    # --- eager reference: TRUE greedy t1..tN
    elg, es = m.prefill(torch.tensor([ids], device=DEV))
    ref, lg, st = [int(elg[0].argmax())], elg, es
    ii = torch.empty(1, dtype=torch.long, device=DEV)
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(N - 1):
        ii.fill_(ref[-1])
        lg, st = m.forward_step(ii, st)
        ref.append(int(lg[0].argmax()))
    torch.cuda.synchronize()
    t_eager = (time.time() - t0) / N * 1000
    # --- capture
    elg, es = m.prefill(torch.tensor([ids], device=DEV))
    ss = m.staticize_states(es)
    out = torch.empty(1, m.E.weight.shape[0], device=DEV)
    ids_buf = torch.tensor([0], device=DEV)
    for _ in range(5):
        m.forward_step_static(ids_buf, ss, out)
    ss = m.staticize_states(es)
    ids_buf.fill_(int(elg[0].argmax()))
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        m.forward_step_static(ids_buf, ss, out)
    # --- replay t1..tN
    got = [int(elg[0].argmax())]
    tmp = torch.empty(1, dtype=torch.long, device=DEV)
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(N - 1):
        tmp.fill_(got[-1])
        ids_buf.copy_(tmp)
        g.replay()
        got.append(int(out[0].argmax()))
    torch.cuda.synchronize()
    t_graph = (time.time() - t0) / N * 1000
    agree = sum(a == b for a, b in zip(ref, got))
    print(f"capture OK; agree={agree}/{N}; eager={t_eager:.2f}ms "
          f"graph={t_graph:.2f}ms (x{t_eager / t_graph:.2f})")
    assert agree == N, "graph replay diverged from true greedy"
    print("CUDA GRAPH PASS")
