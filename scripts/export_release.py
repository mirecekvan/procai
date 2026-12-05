"""Export a training checkpoint as a release file: weights + config only.

procai_v3.pt is 775 MB because it carries the Muon and AdamW state. A release
needs neither: this writes `sd` (weights), `cfg`, `step` and nothing else, in
fp32 and bf16 plus SHA-256 sums. The v3.1 release (from stage3, step 134500)
is 373/187 MB and scores 36/53 + 252/253 held-out arithmetic in both dtypes.
The files load with torch.load(weights_only=True), i.e. without executing
pickle code.

  .venv/bin/python scripts/export_release.py --ckpt checkpoints/procai_v3_stage3.pt --tokenizer checkpoints/bpe_v3_12000_digits.json --name procai_v3_1 --out release/
"""
import argparse
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import torch


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/procai_v3_stage3.pt")
    ap.add_argument("--out", default="release")
    ap.add_argument("--name", default="procai_v3")
    ap.add_argument("--tokenizer", default=None,
                    help="tokenizer JSON to embed (and copy next to the weights); required for the "
                         "digit-split checkpoints, whose numbers the v3 tokenizer would mis-read")
    args = ap.parse_args()
    if not os.path.exists(args.ckpt):
        raise SystemExit(f"{args.ckpt} not found (local training checkpoint; see docs/TRAINING.md)")
    if args.tokenizer is None:
        print("WARNING: no --tokenizer passed, no tokenizer embedded "
              "(night/stage/v3.1 digit checkpoints NEED checkpoints/bpe_v3_12000_digits.json)")
    tok_json = open(args.tokenizer).read() if args.tokenizer else None

    os.makedirs(args.out, exist_ok=True)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    sums = {}
    for tag, dt in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
        # .clone(): compact storage, so the file is the size of the numbers
        sd = {k: (v.to(dt) if v.is_floating_point() else v).clone() for k, v in ck["sd"].items()}
        path = os.path.join(args.out, f"{args.name}_{tag}.pt")
        payload = {"sd": sd, "cfg": cfg, "step": ck.get("step")}
        if tok_json:
            payload["tokenizer_json"] = tok_json
        torch.save(payload, path)
        sums[os.path.basename(path)] = {"sha256": sha256(path), "bytes": os.path.getsize(path)}
        print(f"{path}: {sums[os.path.basename(path)]['bytes']/1e6:.0f} MB")
    if args.tokenizer:
        import shutil
        shutil.copy(args.tokenizer, os.path.join(args.out, os.path.basename(args.tokenizer)))
    with open(os.path.join(args.out, "SHA256SUMS.json"), "w") as f:
        json.dump({"source_step": ck.get("step"), "cfg": [cfg[0], cfg[1], cfg[2], cfg[3]] if len(cfg) == 4 else list(cfg),
                   "files": sums}, f, indent=1)
    print("wrote", os.path.join(args.out, "SHA256SUMS.json"))


if __name__ == "__main__":
    main()
