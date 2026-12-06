"""Byte-level BPE tokenizer (Rust backend, no <unk>).

Why: char-level spells every word letter by letter (128 chars ~= 25 words).
BPE packs ~4-5x more English into the same context and learns whole words,
which is the single biggest quality lever for a small CPU model.
Same interface as CharTokenizer: encode/decode/vocab_size.
"""
import os

from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer


class BPETokenizer:
    def __init__(self, tok):
        self.tok = tok
        self.vocab_size = tok.get_vocab_size()

    def encode(self, text):
        return self.tok.encode(text).ids

    def decode(self, ids):
        return self.tok.decode(list(ids))

    def save(self, path):
        self.tok.save(path)

    @staticmethod
    def load(path):
        return BPETokenizer(Tokenizer.from_file(path))

    @staticmethod
    def from_json(text):
        """Tokenizer from its JSON text (release checkpoints carry it inside the .pt)."""
        return BPETokenizer(Tokenizer.from_str(text))


def ensure_bpe(corpus_path, save_path="checkpoints/bpe_v3_12000.json", vocab_size=12000):
    if os.path.exists(save_path):
        t = BPETokenizer.load(save_path)
        if t.vocab_size == vocab_size:
            print(f"BPE vocab {vocab_size} already trained: {save_path}")
            return t
    print(f"training BPE vocab={vocab_size} on {corpus_path} ...")
    tok = Tokenizer(BPE(byte_fallback=True))
    tok.pre_tokenizer = ByteLevel(add_prefix_space=True)
    tok.decoder = ByteLevelDecoder()
    trainer = BpeTrainer(vocab_size=vocab_size, show_progress=True)
    tok.train([corpus_path], trainer)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    tok.save(save_path)
    t = BPETokenizer(tok)
    print(f"BPE trained: vocab={t.vocab_size}")
    return t


def resolve_tokenizer(model, tok_path, default="checkpoints/bpe_v3_12000.json"):
    """--tok_path wins; else the tokenizer embedded in a release checkpoint; else the default.

    P0 guard: both BPEs are vocab 12000, so size checks can't catch a mismatch -
    a digits ckpt evaluated with old BPE lies silently. New training ckpts record
    their tokenizer (model.ckpt_tok); mismatches and blind defaults warn loudly.
    """
    if tok_path is None and getattr(model, "tokenizer_json", None):
        return BPETokenizer.from_json(model.tokenizer_json)
    rec = getattr(model, "ckpt_tok", None)
    if tok_path is None:
        import sys
        print(f"WARN: no --tok_path given, using default {default}" +
              (f" (ckpt was trained with {rec})" if rec else " (ckpt has no tokenizer record)"),
              file=sys.stderr, flush=True)
    elif rec and os.path.basename(tok_path) != rec:
        import sys
        print(f"WARN: --tok_path {os.path.basename(tok_path)} differs from "
              f"ckpt record {rec} - scores may lie!", file=sys.stderr, flush=True)
    path = tok_path or default
    if not os.path.exists(path):
        raise SystemExit(f"tokenizer not found: {path} (pass --tok_path)")
    return BPETokenizer.load(path)
