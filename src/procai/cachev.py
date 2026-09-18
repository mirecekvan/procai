"""Frozen train/val split cache.

Problem it fixes: training sampled validation batches from the tail of one
flat token file. Whenever the dataset file grew (append-mode collection) or
was re-tokenized, the tail changed -> VAL numbers across resumes were
incomparable (the stale best_val.txt=4.013 vs 4.3x artifact).

Fix: split DOCUMENTS deterministically (sha1(doc) % 100 < val_pct) and store
train/val as two separate frozen files + a manifest. The val file never
changes unless explicitly rebuilt, so VAL is comparable forever.

Documents are joined with an encoded "\\n\\n" boundary so the model never
learns glued cross-document transitions.

Outputs for prefix P (e.g. data/mix_best_bpe_mix8000):
  P_train.npy      int32 train tokens
  P_val.npy        int32 frozen val tokens
  P_manifest.json  counts, source file, sizes, tok file, created
"""
import hashlib
import json
import os
import time

import numpy as onp

SEP_TEXT = "\n\n"


def is_val_doc(text, val_pct=2):
    h = hashlib.sha1(text.encode("utf-8", "ignore")).digest()
    return (int.from_bytes(h[:2], "big") % 100) < val_pct


def iter_docs(path, chunk_mb=64):
    """Yield documents. .jsonl -> one JSON {"text": ...} per line (code with
    blank lines survives); .txt -> split on blank lines (prose). Streaming:
    only one chunk in memory."""
    if path.endswith(".jsonl"):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                yield json.loads(line)["text"]
        return
    carry = ""
    with open(path) as f:
        while True:
            chunk = f.read(int(chunk_mb * 1e6))
            if not chunk:
                break
            carry += chunk
            *docs, carry = carry.split(SEP_TEXT)
            for d in docs:
                d = d.strip()
                if d:
                    yield d
    d = carry.strip()
    if d:
        yield d


def build_split_cache(txt_path, tok, out_prefix, val_pct=2, batch_toks=1_000_000,
                      max_tokens=None):
    """Tokenize docs into frozen train/val npy files. Returns manifest.

    Streaming + int32 throughout (no full-text or int64 peaks). max_tokens
    caps total output via deterministic hash sampling (two passes: count,
    then encode) - for corpora bigger than RAM or training budget.
    """
    os.makedirs(os.path.dirname(out_prefix) or ".", exist_ok=True)
    t0 = time.time()
    keep_prob = 1.0
    if max_tokens:
        n_docs, n_chars = 0, 0
        for d in iter_docs(txt_path):
            n_docs += 1
            n_chars += len(d)
        # ~4 chars/token heuristic for the sampling fraction
        keep_prob = min(1.0, max_tokens / max(1, n_chars / 4))
        print(f"split-cache: {n_docs} docs, {n_chars/1e6:.0f} MB chars, "
              f"sampling {keep_prob*100:.1f}% for ~{max_tokens/1e6:.0f}M toks",
              flush=True)
    sep = list(tok.encode(SEP_TEXT))
    train_parts, val_parts = [], []
    buf_t, buf_v, n_t, n_v = [], [], 0, 0
    n_tok_t, n_tok_v, n_doc_t, n_doc_v, n_skip = 0, 0, 0, 0, 0

    def flush(buf, parts):
        ids = []
        for d in buf:
            ids.extend(tok.encode(d))
            ids.extend(sep)
        parts.append(onp.array(ids, dtype=onp.int32))
        return len(parts[-1])

    for d in iter_docs(txt_path):
        d = d.strip()
        if not d:
            n_skip += 1
            continue
        if max_tokens and keep_prob < 1.0:
            h = hashlib.sha1(d.encode("utf-8", "ignore")).digest()
            if (int.from_bytes(h[2:4], "big") % 10000) >= keep_prob * 10000:
                n_skip += 1
                continue
        if is_val_doc(d, val_pct):
            buf_v.append(d)
            n_v += len(d)
            n_doc_v += 1
            if n_v >= batch_toks * 4:
                n_tok_v += flush(buf_v, val_parts)
                buf_v, n_v = [], 0
        else:
            buf_t.append(d)
            n_t += len(d)
            n_doc_t += 1
            if n_t >= batch_toks * 4:
                n_tok_t += flush(buf_t, train_parts)
                buf_t, n_t = [], 0
    if buf_t:
        n_tok_t += flush(buf_t, train_parts)
    if buf_v:
        n_tok_v += flush(buf_v, val_parts)

    train = onp.concatenate(train_parts).astype(onp.int32)
    val = onp.concatenate(val_parts).astype(onp.int32)
    del train_parts, val_parts
    onp.save(out_prefix + "_train.npy", train)
    onp.save(out_prefix + "_val.npy", val)
    manifest = {
        "txt": os.path.abspath(txt_path),
        "val_pct": val_pct,
        "boundary": SEP_TEXT,
        "docs_train": n_doc_t,
        "docs_val": n_doc_v,
        "tokens_train": int(len(train)),
        "tokens_val": int(len(val)),
        "dtype": "int32",
        "max_tokens": max_tokens,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(out_prefix + "_manifest.json", "w") as f:
        json.dump(manifest, f, indent=1)
    del train, val
    print(f"split-cache done in {time.time()-t0:.0f}s: "
          f"train={n_tok_t} toks/{n_doc_t} docs, val={n_tok_v} toks/{n_doc_v} docs "
          f"(skipped: {n_skip})", flush=True)
    return manifest


def split_paths(cache_prefix):
    """Trio paths for a prefix; all must exist to count as a frozen split."""
    return (cache_prefix + "_train.npy",
            cache_prefix + "_val.npy",
            cache_prefix + "_manifest.json")


def has_split(cache_prefix):
    return all(os.path.exists(p) for p in split_paths(cache_prefix))


def load_split(cache_prefix):
    """Returns (train_ids, val_ids, manifest); raises if trio incomplete."""
    tr_p, va_p, ma_p = split_paths(cache_prefix)
    if not all(os.path.exists(p) for p in (tr_p, va_p, ma_p)):
        raise FileNotFoundError(f"incomplete frozen split for prefix {cache_prefix}")
    with open(ma_p) as f:
        manifest = json.load(f)
    train = onp.load(tr_p)
    val = onp.load(va_p)
    assert manifest["tokens_train"] == len(train), "train npy != manifest"
    assert manifest["tokens_val"] == len(val), "val npy != manifest"
    return train, val, manifest
