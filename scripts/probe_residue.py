"""S2 at scale, Phase 1: are residues linearly readable in frozen v3.1?

Tiny S2 died on joint training (weak aux learns nothing, strong aux kills the
trunk). This asks the cheaper question: with a CONVERGED trunk frozen, can
linear m^/n^ heads read residues at all? Placements: EARLY (m^@block8,
n^@block10, per the amendment) vs FINAL (both on top hidden).
PASS (>=0.85 m9) -> Phase 2 (best-of-8 rejection gain). Else S2 is dead.

  .venv/bin/python scripts/probe_residue.py --device cuda  # ~10 min GPU
"""
import argparse
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn.functional as F

import make_synth as ms
from procai.audit import ResidueHeads, residue_targets, trunk_forward
from procai.bpe import BPETokenizer
from procai.torch_model import model_from_ckpt


def rows(n, seed):
    rng = random.Random(seed)
    ms.MODE = "train"
    out = []
    for _ in range(n):
        p, a = ms.gen_arith(rng)
        if a.lstrip("-").isdigit():
            out.append((p, a))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="release/procai_v3_1_fp32.pt")
    ap.add_argument("--tok_path", default="checkpoints/bpe_v3_12000_digits.json")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--n_train", type=int, default=2500)
    ap.add_argument("--n_test", type=int, default=500)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mlp", type=int, default=0,
                    help="hidden width for MLP heads (0 = linear; linear failure "
                         "with MLP success means the feature exists nonlinearly)")
    args = ap.parse_args()
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(args.device)
    model, ck = model_from_ckpt(args.ckpt, map_location=args.device)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    tok = BPETokenizer.load(args.tok_path)
    d = model.E.weight.shape[1]
    heads_e = ResidueHeads(d, hidden=args.mlp).to(dev)
    heads_f = ResidueHeads(d, hidden=args.mlp).to(dev)
    opt = torch.optim.AdamW(list(heads_e.parameters()) + list(heads_f.parameters()), lr=args.lr)
    train = rows(args.n_train, args.seed)
    test = rows(args.n_test, args.seed + 1)

    def batch(rs):
        enc = [tok.encode(p) for p, _ in rs]
        mx = max(len(e) for e in enc)
        b = torch.tensor([e + [0] * (mx - len(e)) for e in enc], device=dev)
        pos = torch.tensor([len(e) - 1 for e in enc], device=dev)
        m = torch.tensor([residue_targets(a)[0] for _, a in rs], device=dev)
        n = torch.tensor([residue_targets(a)[1] for _, a in rs], device=dev)
        return b, pos, m, n

    for step in range(args.steps):
        bs = random.sample(train, args.batch)
        b, pos, m, n = batch(bs)
        with torch.no_grad():
            _, final, hmap = trunk_forward(model, b, read_blocks=(8, 10))
        opt.zero_grad()
        ce = heads_e.loss(hmap[8].gather(1, pos.view(-1, 1, 1).expand(-1, 1, d)).squeeze(1),
                          hmap[10].gather(1, pos.view(-1, 1, 1).expand(-1, 1, d)).squeeze(1), m, n)
        cf = heads_f.loss(final.gather(1, pos.view(-1, 1, 1).expand(-1, 1, d)).squeeze(1),
                          None, m, n)
        (ce[0] + ce[1] + cf[0] + cf[1]).backward()
        opt.step()
    res = {}
    with torch.no_grad():
        for name, hs, get in (("early", heads_e, lambda h, f: (h[8], h[10])),
                              ("final", heads_f, lambda h, f: (f, f))):
            ok9 = ok11 = tot = 0
            for i in range(0, len(test), args.batch):
                b, pos, m, n = batch(test[i:i + args.batch])
                _, final, hmap = trunk_forward(model, b, read_blocks=(8, 10))
                hm, hn = get(hmap, final)
                pm, pn = hs.predict(hm.gather(1, pos.view(-1, 1, 1).expand(-1, 1, d)).squeeze(1),
                                    hn.gather(1, pos.view(-1, 1, 1).expand(-1, 1, d)).squeeze(1))
                ok9 += (pm == m).sum().item()
                ok11 += (pn == n).sum().item()
                tot += len(m)
            res[name] = (ok9 / tot, ok11 / tot)
    print(f"PROBE m9 early/final {res['early'][0]:.3f}/{res['final'][0]:.3f} | "
          f"n11 early/final {res['early'][1]:.3f}/{res['final'][1]:.3f}")
    m9e = res["early"][0]
    print("PROBE " + ("PASS: run Phase 2 (rejection gain)" if m9e >= 0.85 else
                      "FAIL: residues not linearly readable, S2 dead at scale"))


if __name__ == "__main__":
    main()
