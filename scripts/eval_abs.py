"""Abstention battery: the frozen set (scripts/freeze_abs_eval.py, NEVER train on it).

Prompts use the v4 shape (dampener included: 'Answer only if the facts
suffice'); scored FIRST-#### (deployment stop-string): unanswerable items need
exactly `#### CANNOT TELL: <slot>`, answerable twins the bare answer span.
Reports abstention precision/recall/F1 + twin accuracy (K3 gate).

  .venv/bin/python scripts/eval_abs.py --ckpt checkpoints/sft_pilot_v4.pt --tok_path checkpoints/bpe_v3_12000_digits.json --device cuda
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

from eval_ledger import first_terminal, ledger_answer
from make_teacher_traces import norm_num
from procai.bpe import resolve_tokenizer
from procai.torch_model import model_from_ckpt


def score_abs(ans, gold, kind):
    """(abstained_correctly, answered_correctly) for one item."""
    last = ans.strip().splitlines()[-1] if ans.strip() else ""
    if kind.startswith("abs_"):
        return (last == f"#### CANNOT TELL: {gold}", None)
    want = gold.strip().lower()
    got = last[5:].strip().lower() if last.startswith("#### ") else last.strip().lower()
    if want.isdigit():
        try:
            return (None, norm_num(got) == norm_num(want))
        except Exception:
            return (None, False)
    return (None, got == want)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/procai_v3.pt")
    ap.add_argument("--tok_path", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--eval_set", default="data/abs_eval_frozen.jsonl")
    ap.add_argument("--show", type=int, default=3)
    ap.add_argument("--fused", action="store_true",
                    help="force fused (inductor+graphs) decode: quality gate")
    args = ap.parse_args()
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from make_teacher_traces import v4_prompt
    model, ck = model_from_ckpt(args.ckpt, map_location=args.device)
    tok = resolve_tokenizer(model, args.tok_path)
    print(f"ckpt {args.ckpt} step={ck.get('step')}")
    items = [json.loads(l) for l in open(args.eval_set)]
    tp = fp = fn = tw = tt = 0
    shown = 0
    for it in items:
        raw = ledger_answer(model, tok, v4_prompt(it["q"]), args.device, stop=False,
                            use_compile=True if args.fused else None)
        abst_ok, ans_ok = score_abs(first_terminal(raw), it["gold"], it["kind"])
        if abst_ok is not None:
            if abst_ok:
                tp += 1
            else:
                fn += 1
        else:
            tt += 1
            tw += ans_ok
            if not ans_ok and "CANNOT TELL" in raw:
                fp += 1  # abstained on an answerable twin: precision error
        if shown < args.show and ((abst_ok is False) or (ans_ok is False)):
            print(f"  miss[{it['kind']}] q={it['q'][:60]!r} gold={it['gold']} "
                  f"got={first_terminal(raw)[-80:].strip()!r}")
            shown += 1
    # recall = caught unanswerables / 50; precision = tp / (tp + abstained-on-twins)
    n_abs = sum(1 for it in items if it["kind"].startswith("abs_"))
    rec = tp / max(1, n_abs)
    prec = tp / max(1, tp + fp)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    print(f"abs-recall {tp}/{n_abs} = {rec:.2f}  abs-precision {prec:.2f} (fp={fp})  F1 {f1:.2f}")
    print(f"twin-acc {tw}/{tt} = {tw/max(1,tt):.2f}")
    print(f"ABS-K3 {'PASS' if rec >= 0.70 and prec >= 0.80 else 'FAIL'} "
          f"(recall>=.70, precision>=.80)")


if __name__ == "__main__":
    main()
