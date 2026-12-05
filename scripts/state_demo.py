"""Demo: a conversation is a ~5 MB file you can save, restore and fork.

  1. feed a prompt once, write the whole model state to a file
  2. restore it and continue - must equal continuing from memory, and must equal
     the ordinary prompt -> generate path (greedy)
  3. fork the one saved state into k different continuations without re-reading
     the prompt

  .venv/bin/python scripts/state_demo.py --ckpt release/procai_v3_1_bf16.pt --prompt "The history of science shows that " --k 4
"""
import argparse
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import torch

from procai.bpe import resolve_tokenizer
from procai.sample import generate_batched
from procai.state import continue_from, load_state, repeat_state, save_state, state_numel
from procai.torch_model import model_from_ckpt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/procai_v3.pt")
    ap.add_argument("--tok_path", default=None,
                    help="BPE vocab (default: embedded in release ckpt, else v3)")
    ap.add_argument("--prompt", default="The history of science shows that ")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default=None, help="keep the state file here (default: temp, deleted)")
    args = ap.parse_args()
    if not os.path.exists(args.ckpt):
        raise SystemExit(f"{args.ckpt} not found - download the release (README Quickstart) "
                         f"or pass --ckpt to a local training checkpoint")

    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    model, _ = model_from_ckpt(args.ckpt, map_location=args.device)
    tok = resolve_tokenizer(model, args.tok_path)
    ids = torch.tensor([tok.encode(args.prompt)], device=args.device)

    t0 = time.time()
    with torch.no_grad():
        logits, states = model.prefill(ids, None)
    print(f"prefill {ids.shape[1]} tokens in {time.time()-t0:.2f}s")

    path = args.out or os.path.join(tempfile.mkdtemp(), "conversation.state")
    save_state(path, states, logits, {"prompt": args.prompt, "ckpt": args.ckpt})
    print(f"state: {state_numel(states):,} numbers -> {os.path.getsize(path)/1e6:.2f} MB on disk ({path})")

    # 2. restore and continue; compare three greedy paths
    mem, _ = continue_from(model, states, logits, args.n, greedy=True)
    st2, lg2, _ = load_state(path, args.device)
    disk, _ = continue_from(model, st2, lg2, args.n, greedy=True)
    full = generate_batched(model, tok, args.prompt, k=1, n=args.n, greedy=True)[0]
    txt_disk = tok.decode(tok.encode(args.prompt) + disk[0])
    print(f"restored == in-memory : {mem == disk}")
    print(f"restored == full path : {txt_disk == full}")
    if not (mem == disk and txt_disk == full):
        raise SystemExit("MISMATCH: restored state does not reproduce the original continuation")

    # 3. fork
    t0 = time.time()
    st_k, lg_k = repeat_state(st2, lg2, args.k)
    outs, _ = continue_from(model, st_k, lg_k, args.n, temp=0.9, top_k=40)
    print(f"\nforked {args.k} continuations from the one saved state in {time.time()-t0:.2f}s "
          f"(prompt not re-read):")
    for i, o in enumerate(outs):
        print(f"--- branch {i + 1}: {args.prompt}{tok.decode(o)!r}"[:230])
    if not args.out:
        os.remove(path)


if __name__ == "__main__":
    main()
