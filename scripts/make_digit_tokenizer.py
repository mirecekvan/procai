"""Build a digit-splitting variant of the v3 tokenizer WITHOUT changing the vocabulary.

v3 tokenizes numbers with whatever merges the BPE happened to learn:
  125 -> [' 1','25'], 144 -> [' 14','4'], 84721 -> [' 8','47','21'], 2024 -> [' 20','24']
so the place value of a digit depends on which merge fired. Splitting every digit
into its own token (the first one keeps the leading space: ' 1','2','5') gives
arithmetic an aligned, regular representation. The token ids and the 12,000 merges
are untouched - only the pre-tokenizer regex changes (`\\p{N}+` -> `\\p{N}`) - so the
v3 weights load unchanged; the model just has to learn to read numbers this way.

  .venv/bin/python scripts/make_digit_tokenizer.py
"""
import json
import sys

from tokenizers import Regex, Tokenizer
from tokenizers.normalizers import Prepend
from tokenizers.pre_tokenizers import ByteLevel, Sequence, Split

SRC = "checkpoints/bpe_v3_12000.json"
DST = "checkpoints/bpe_v3_12000_digits.json"
# GPT-2 pre-tokenizer regex with one digit per piece
PATTERN = r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


def build():
    tok = Tokenizer.from_file(SRC)
    # add_prefix_space=True would prepend a space to EVERY piece after the Split, so the
    # leading space of the original tokenizer is reproduced by a normalizer instead.
    # (Differs from v3 only for a text that already starts with a space; corpus docs
    # are stripped and prompts do not start with one.)
    tok.normalizer = Prepend(" ")
    tok.pre_tokenizer = Sequence([Split(Regex(PATTERN), behavior="isolated", invert=False),
                                  ByteLevel(add_prefix_space=False, use_regex=False)])
    return tok


if __name__ == "__main__":
    old, new = Tokenizer.from_file(SRC), build()
    assert old.get_vocab() == new.get_vocab(), "vocab changed"
    texts = ["The capital of France is Paris, and the sun rises in the east.",
             "def f(x):\n    return x + 1  # add one\n", "Hello, world! It's a test.",
             "Mid  double spaces and 'quotes' and don't", "Line one.\n\nLine two!"]
    for t in texts:
        a, b = old.encode(t).ids, new.encode(t).ids
        print("numberless text identical:", a == b, repr(t[:40]))
        if a != b:
            sys.exit("pre-tokenizer changed non-number text")
        assert new.decode(b) == old.decode(a)
    for t in ["17 + 25 = 42", "144 / 12 = 12", "125", "84721", "2024", "3.14 and 1,000", "x2 b4 7th"]:
        ids = new.encode(t).ids
        assert new.decode(ids) == old.decode(old.encode(t).ids), t  # lossless round trip
        print(f"{t!r:18s} -> {[new.decode([i]) for i in ids]}")
    new.save(DST)
    print("saved", DST)
