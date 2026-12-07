"""Guard: the static (compiled/graph) decode path matches the eager path.

Proves forward_step_static == forward_step token-for-token, from scratch,
across the prefill->staticize handoff, and across the warm->full window
transition at pos 512 (both mask variants + the switch), plus compile-once
(1 graph for N steps). Run on CPU after any torch_model.py change that
touches the step, rope, or attention paths:

  .venv/bin/python scripts/static_check.py               # numerics (~60 s)
  .venv/bin/python scripts/static_check.py --compile     # + torch.compile (~2 min)

Bounds (measured 2026-12-07, v3.1 fp32): maxdiff ~1e-05, argmax 30/30 all.
The assert thresholds are 10x above measured with a margin for BLAS drift,
not a license to regress: any argmax mismatch fails.
"""
import argparse
import sys
import time

import torch

sys.path.insert(0, "src")
from procai.bpe import resolve_tokenizer
from procai.sample import _StepRunner, _eager_pos_window
from procai.torch_model import model_from_ckpt


def run_pair(m, steps, prefill_ids=None, tag="", use_runner=False):
    V = m.E.weight.shape[0]
    es = None
    if prefill_ids is not None:
        elg, es = m.prefill(prefill_ids)
        ids = torch.tensor([int(elg[0].argmax())])
    else:
        ids = torch.tensor([100])
    pos0, W = _eager_pos_window(m, es) if es is not None else (0, None)
    if use_runner:  # production switching machinery (backend per device)
        backend = ("graph" if next(m.parameters()).is_cuda else "compiled")
        runner = _StepRunner(m, 1, es, backend)
    else:
        out = torch.empty(1, V)
        ss = (m.staticize_states(es) if es is not None
              else m.init_static_states(1))
    md, agree = 0.0, 0
    for j in range(steps):
        elg, es = m.forward_step(ids, es)
        if use_runner:
            lg = runner.step(ids, j)
        else:
            full = W is not None and (pos0 + j) >= W
            m.forward_step_static(ids, ss, out, full)
            lg = out
        md = max(md, (elg - lg).abs().max().item())
        agree += int(elg[0].argmax()) == int(lg[0].argmax())
        ids = torch.tensor([int(elg[0].argmax())])
    print(f"{tag}: maxdiff={md:.3e} argmax={agree}/{steps}", flush=True)
    assert agree == steps, f"{tag}: argmax mismatch {agree}/{steps}"
    assert md < 1e-4, f"{tag}: maxdiff {md:.3e} over 1e-4"
    return md


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="release/procai_v3_1_fp32.pt")
    ap.add_argument("--tok_path", default="checkpoints/bpe_v3_12000_digits.json")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--compile", action="store_true",
                    help="also prove torch.compile(dynamic=False) captures 1 graph")
    args = ap.parse_args()
    torch.set_num_threads(4)
    m, _ = model_from_ckpt(args.ckpt)
    tok = resolve_tokenizer(m, args.tok_path)
    m.eval()
    with torch.no_grad():
        run_pair(m, args.steps, tag="(a) from-scratch")
        fill = tok.encode("The quick brown fox jumps over lazy dogs. " * 40)[:600]
        run_pair(m, args.steps, torch.tensor([fill]), tag="(b) prefill-handoff")
        fill500 = tok.encode("The quick brown fox jumps over lazy dogs. " * 40)[:500]
        run_pair(m, args.steps, torch.tensor([fill500]),
                 tag="(d) window-transition", use_runner=True)
        if args.compile:
            es = None
            for _ in range(5):  # warm _INV_CACHE or it costs 1 recompile
                _, es = m.forward_step(torch.tensor([7]), es)
            from torch._dynamo.utils import counters
            counters["stats"]["unique_graphs"] = 0
            ss = m.init_static_states(1)
            out = torch.empty(1, m.E.weight.shape[0])
            ids = torch.tensor([100])
            cstep = torch.compile(m.forward_step_static, dynamic=False, fullgraph=True)
            t0 = time.time()
            cstep(ids, ss, out)
            t_c = time.time() - t0
            t0 = time.time()
            for _ in range(20):
                ids = torch.tensor([int(out[0].argmax())])
                cstep(ids, ss, out)
            t_r = (time.time() - t0) / 20 * 1000
            n = counters["stats"]["unique_graphs"]
            print(f"(c) compile-once: graphs={n} compile={t_c:.1f}s replay={t_r:.1f}ms",
                  flush=True)
            assert n == 1, f"expected 1 graph, got {n}"
    print("STATIC CHECK PASS")


if __name__ == "__main__":
    main()
