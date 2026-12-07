"""LEDGER work-mode eval: can the student solve problems by writing LEDGER traces?

Prompt = the v3/v4 teacher shape (GIVEN/WANT/steps/CHECK/####); scored by the
#### number (check_trace: last-marker-wins + numeric norm). Items the student
never trained on: GSM8K-test (strict: teacher used GSM8K-train) + fresh-seed
synth instances. Greedy, 256 tokens.

  .venv/bin/python scripts/eval_ledger.py --ckpt checkpoints/sft_pilot_v3.pt --tok_path checkpoints/bpe_v3_12000_digits.json --device cuda
"""
import argparse
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

import make_synth as ms
from make_teacher_traces import check_trace, gold_answer, v3_prompt, v4_prompt
from procai.bpe import resolve_tokenizer
from procai.torch_model import model_from_ckpt


@torch.no_grad()
def ledger_answer(model, tok, prompt, dev, n=256, stop=True, use_compile=None,
                      info=None):
    """Greedy decode, stateful (prefill once + forward_step per token).

    Same greedy tokens as the old re-feed loop (prefill/step match the full
    forward: maxdiff 3.3e-05, 100% top-1 over 1024 positions), at O(T + n)
    instead of O(n*T). stop=True breaks after the first complete #### line:
    LEDGER scoring only reads first_terminal(raw), so the truncated answer
    is byte-identical while ~61% of decode tokens are skipped. Callers whose
    score reads past the terminal (eval_abs fp: "CANNOT TELL" anywhere in the
    256) must pass stop=False. use_compile (None = auto, see
    sample._mode_order) decodes through graphs/compiled step where faster
    (identical tokens); any failure falls back LOUDLY (stderr) to the eager
    loop. info: optional dict filled with {"mode": ..., "fallback_from":
    [...]}."""
    ids = tok.encode(prompt)
    logits, states = model.prefill(torch.tensor([ids], device=dev))
    from procai.sample import _mode_order, _loud_fallback
    modes = _mode_order(model, 1, n, use_compile)
    failed = []
    for mi, mode in enumerate(modes):
        try:
            if mode in ("graph", "gsample"):  # greedy: gsample == graph loop
                from procai.sample import graphed_step_for, staticize_into
                replay, sst, sout, ibuf = graphed_step_for(model, 1)
                staticize_into(model, sst, states)
                fbuf = torch.empty(1, dtype=torch.long, device=dev)

                def step(t, _r=replay, _b=fbuf):
                    _b.fill_(t)
                    return _r(_b)
            elif mode == "compiled":
                from procai.sample import compiled_step_for, staticize_into
                fn, sst, sout = compiled_step_for(model, 1)
                staticize_into(model, sst, states)
                fbuf = torch.empty(1, dtype=torch.long, device=dev)

                def step(t, _f=fn, _s=sst, _o=sout, _b=fbuf):
                    _b.fill_(t)
                    return _f(_b, _s, _o)
            else:
                cell = [states]
                fbuf = torch.empty(1, dtype=torch.long, device=dev)

                def step(t, _c=cell, _b=fbuf):
                    _b.fill_(t)
                    lg, ns = model.forward_step(_b, _c[0])
                    _c[0] = ns
                    return lg
            new, cur = [], logits
            for _ in range(n):
                t = int(cur[0].argmax())
                new.append(t)
                if stop:  # first complete line starting with "#### "
                    tail = tok.decode(new)
                    i = 0 if tail.startswith("#### ") else tail.find("\n#### ")
                    if i >= 0 and tail.find("\n", i + 1) >= 0:
                        break
                cur = step(t)
            if info is not None:
                info["mode"] = mode
                info["fallback_from"] = failed
            return tok.decode(new)
        except Exception as e:
            failed.append(mode)
            if mi == len(modes) - 1:
                raise
            _loud_fallback("ledger_answer", mode, modes[mi + 1], e)
            continue


def first_terminal(raw):
    """Truncate after the first #### line (inclusive): deployment uses a stop
    string, so the FIRST marker is the answer. Last-wins would score the
    post-answer ramble (####-spam, new 'Problem:') instead of the solution."""
    out = []
    for line in raw.splitlines():
        out.append(line)
        if line.strip().startswith("#### "):
            break
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/procai_v3.pt")
    ap.add_argument("--tok_path", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--prompt_version", choices=["v3", "v4"], default="v3")
    ap.add_argument("--n_gsm", type=int, default=100)
    ap.add_argument("--n_synth", type=int, default=100)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--show", type=int, default=2)
    ap.add_argument("--save_raw", default=None, help="jsonl path for raw generations")
    args = ap.parse_args()
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ck = model_from_ckpt(args.ckpt, map_location=args.device)
    tok = resolve_tokenizer(model, args.tok_path)
    try:  # one warmup for the whole run; every item reuses the cache
        from procai.sample import graphed_step_for, compiled_step_for
        try:
            graphed_step_for(model, 1)
        except Exception:
            compiled_step_for(model, 1)
    except Exception:
        pass
    fmt = v4_prompt if args.prompt_version == "v4" else v3_prompt
    print(f"ckpt {args.ckpt} step={ck.get('step')} prompt={args.prompt_version}")
    rng = random.Random(args.seed)
    ms.MODE = "train"  # fresh-seed instances (unseen); templates intentionally shared
    items = []
    for _ in range(args.n_synth):
        p, a = (ms.gen_multi if rng.random() < 0.5 else ms.gen_arith2)(rng)
        items.append((p, a, "synth"))
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="test")
    for i in random.Random(args.seed + 1).sample(range(len(ds)), args.n_gsm):
        want = gold_answer(ds[i]["answer"])
        if want is not None:
            items.append((ds[i]["question"].strip(), want, "gsm8k"))
    ok, tot = {}, {}
    shown = 0
    raws = []
    for p, want, kind in items:
        raw = ledger_answer(model, tok, fmt(p), args.device)
        ans = first_terminal(raw)
        hit = check_trace(ans, want)
        ok[kind] = ok.get(kind, 0) + hit
        tot[kind] = tot.get(kind, 0) + 1
        raws.append({"q": p, "want": want, "kind": kind, "hit": hit, "raw": ans})
        if not hit and shown < args.show:
            print(f"    miss[{kind}] want={want} got={ans[-150:].strip()!r}")
            shown += 1
    if args.save_raw:
        import json
        with open(args.save_raw, "w") as f:
            for r in raws:
                f.write(json.dumps(r) + "\n")
    for kind in sorted(tot):
        print(f"ledger-{kind:6s} {ok[kind]:3d}/{tot[kind]}")
    print(f"LEDGER-TOTAL {sum(ok.values())}/{sum(tot.values())}")


if __name__ == "__main__":
    main()
