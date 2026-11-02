"""Stage 2 data: numbers-heavy synthetic tasks, carry-balanced, tokenized with the digit tokenizer.
(A script file with a __main__ guard on purpose: multiprocessing 'spawn' re-imports the main module,
and an unguarded `python -` heredoc re-ran the whole build in every worker.)"""
import os
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from procai.bpe import BPETokenizer
from procai.cachev import build_split_cache

TOK = "checkpoints/bpe_v3_12000_digits.json"


def main():
    if not os.path.exists("data/synth_v2.jsonl"):
        subprocess.run([sys.executable, "scripts/make_synth.py", "--profile", "arith", "--balance", "--seed", "1",
                        "--n", "2400000", "--out", "data/synth_v2.jsonl"], check=True)
    if not os.path.exists("data/synth_v2_train.npy"):
        build_split_cache("data/synth_v2.jsonl", BPETokenizer.load(TOK), "data/synth_v2", val_pct=0,
                          tok_path=TOK, workers=int(os.environ.get("BUILD_WORKERS", "6")))


if __name__ == "__main__":
    main()
