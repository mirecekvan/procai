"""Tokenize a replay sample of the v3 corpus and the synthetic tasks with the DIGIT tokenizer.

The overnight run (scripts/overnight.sh) continues v3 on text whose numbers are split one
digit per token, so BOTH sources must be tokenized that way: the old token arrays
(data/train_v3full_*) use the irregular number merges and would teach the model two
conventions at once.

  replay  ~127M tokens, hash-sampled from data/mix_v2.jsonl (110M max_tokens target) -> data/replay_digits_v3_{train,val}.npy
  synth   data/synth_v1.jsonl (scripts/make_synth.py)         -> data/synth_v1_{train,val}.npy
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from procai.bpe import BPETokenizer
from procai.cachev import build_split_cache

TOK = "checkpoints/bpe_v3_12000_digits.json"


def main():
    if not os.path.exists("data/synth_v1.jsonl"):
        raise SystemExit("data/synth_v1.jsonl not found - generate it with scripts/make_synth.py first")
    if not os.path.exists("data/mix_v2.jsonl"):
        raise SystemExit("data/mix_v2.jsonl not found - 9.6 GB local-only corpus (see docs/TRAINING.md)")
    workers = int(os.environ.get("BUILD_WORKERS", "8"))
    tok = BPETokenizer.load(TOK)
    if not os.path.exists("data/synth_v1_train.npy"):
        build_split_cache("data/synth_v1.jsonl", tok, "data/synth_v1", val_pct=0, tok_path=TOK, workers=workers)
    if not os.path.exists("data/replay_digits_v3_train.npy"):
        build_split_cache("data/mix_v2.jsonl", tok, "data/replay_digits_v3", val_pct=2,
                          max_tokens=110_000_000, tok_path=TOK, workers=workers)


if __name__ == "__main__":
    main()
