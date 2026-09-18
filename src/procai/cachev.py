"""Frozen train/val split cache.

Problem it fixes: training sampled validation batches from the tail of one
flat token file. Whenever the dataset file grew (append-mode collection) or
was re-tokenized, the tail changed -> VAL numbers across resumes were
incomparable (the stale best_val.txt=4.013 vs 4.3x artifact).

Fix: split DOCUMENTS deterministically (sha1(doc) % 100 < val_pct) and store
train/val as two separate frozen files + a manifest. The val file never
changes unless explicitly rebuilt, so VAL is comparable forever.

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


def is_val_doc(text, val_pct=2):
    h = hashlib.sha1(text.encode("utf-8", "ignore")).digest()
    return (int.from_bytes(h[:2], "big") % 100) < val_pct


def build_split_cache(txt_path, tok, out_prefix, val_pct=2, batch_mb=4):
    """Tokenize txt docs into frozen train/val npy files. Returns manifest."""
    os.makedirs(os.path.dirname(out_prefix) or ".", exist_ok=True)
    t0 = time.time()
    with open(txt_path) as f:
        raw = f.read()
    txt_size = len(raw)
    docs = raw.split("\n\n")
    del raw
    print(f"split-cache: {len(docs)} raw docs from {txt_path} ({txt_size/1e6:.0f} MB)",
          flush=True)

    train_parts, val_parts = [], []
    buf_t, buf_v, size_t, size_v = [], [], 0, 0
    n_tok_t, n_tok_v, n_doc_t, n_doc_v = 0, 0, 0, 0
    skipped = 0
    target = int(batch_mb * 1e6)

    def flush(buf, parts):
        ids = []
        for d in buf:
            ids.extend(tok.encode(d))
        parts.append(onp.array(ids, dtype=onp.int64))
        return sum(len(p) for p in [parts[-1]])

    for d in docs:
        d = d.strip()
        if not d:
            skipped += 1
            continue
        if is_val_doc(d, val_pct):
            buf_v.append(d)
            size_v += len(d)
            n_doc_v += 1
            if size_v >= target:
                n_tok_v += flush(buf_v, val_parts)
                buf_v, size_v = [], 0
        else:
            buf_t.append(d)
            size_t += len(d)
            n_doc_t += 1
            if size_t >= target:
                n_tok_t += flush(buf_t, train_parts)
                buf_t, size_t = [], 0
    del docs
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
        "txt_chars": txt_size,
        "val_pct": val_pct,
        "docs_train": n_doc_t,
        "docs_val": n_doc_v,
        "tokens_train": int(len(train)),
        "tokens_val": int(len(val)),
        "dtype": "int32",
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(out_prefix + "_manifest.json", "w") as f:
        json.dump(manifest, f, indent=1)
    del train, val
    print(f"split-cache done in {time.time()-t0:.0f}s: "
          f"train={n_tok_t} toks/{n_doc_t} docs, val={n_tok_v} toks/{n_doc_v} docs "
          f"(skipped empties: {skipped})", flush=True)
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
