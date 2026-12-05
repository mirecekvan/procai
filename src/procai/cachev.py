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

Outputs for prefix P (e.g. data/train_v3full_bpe_v3_12000):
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


def _tok_worker(args):
    """Worker: tokenize line range [a, b) of temp jsonl -> part npy files."""
    import os as _os
    _os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from procai.bpe import BPETokenizer
    (path, tok_path, a, b, side, tmpdir, idx, sep) = args
    tok = BPETokenizer.load(tok_path)
    parts, n_toks, n_docs = [], 0, 0
    buf, n_chars = [], 0
    with open(path) as f:
        for ln, line in enumerate(f):
            if ln < a:
                continue
            if ln >= b:
                break
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)["text"]
            buf.append(d)
            n_chars += len(d)
            if n_chars >= 4_000_000:
                ids = []
                for dd in buf:
                    ids.extend(tok.encode(dd))
                    ids.extend(sep)
                parts.append(onp.array(ids, dtype=onp.int32))
                n_toks += len(parts[-1])
                n_docs += len(buf)
                buf, n_chars = [], 0
    if buf:
        ids = []
        for dd in buf:
            ids.extend(tok.encode(dd))
            ids.extend(sep)
        parts.append(onp.array(ids, dtype=onp.int32))
        n_toks += len(parts[-1])
        n_docs += len(buf)
    out = os.path.join(tmpdir, f"part_{idx}_{side}.npy")
    if parts:
        onp.save(out, onp.concatenate(parts))
    else:
        onp.save(out, onp.zeros(0, dtype=onp.int32))
    return (side, idx, out, n_toks, n_docs)


def build_split_cache(txt_path, tok, out_prefix, tok_path, val_pct=2,
                      max_tokens=None, workers=None):
    """Tokenize docs into frozen train/val npy files. Returns manifest.

    Streaming + int32 throughout (no full-text or int64 peaks). max_tokens
    caps total output via deterministic hash sampling (two passes: count,
    then encode) - for corpora bigger than RAM or training budget.
    workers: parallel tokenizer processes (default: all but 2 cores).
    Output is bit-identical regardless of worker count (ordered chunks).
    tok_path: tokenizer file (workers load it; recorded in the manifest).
    """
    import multiprocessing as mp
    os.makedirs(os.path.dirname(out_prefix) or ".", exist_ok=True)
    if workers is None:
        workers = max(1, (os.cpu_count() or 4) - 2)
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
    tmpdir = out_prefix + "_parts"
    os.makedirs(tmpdir, exist_ok=True)
    train_tmp = os.path.join(tmpdir, "train_docs.jsonl")
    val_tmp = os.path.join(tmpdir, "val_docs.jsonl")
    n_doc_t, n_doc_v, n_skip = 0, 0, 0
    with open(train_tmp, "w") as ft, open(val_tmp, "w") as fv:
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
            line = json.dumps({"text": d}) + "\n"
            if is_val_doc(d, val_pct):
                fv.write(line)
                n_doc_v += 1
            else:
                ft.write(line)
                n_doc_t += 1
    print(f"split-cache: assigned train={n_doc_t} val={n_doc_v} skipped={n_skip} "
          f"({time.time()-t0:.0f}s), tokenizing on {workers} workers...", flush=True)
    check_tok = tok if not isinstance(tok, str) else None
    # NOTE: sep encoded in isolation differs subtly from per-doc boundary
    # encoding under prefix-space BPE (systematic artifact on every doc;
    # frozen caches keep it - do not "fix" without a new lineage).
    sep = list((check_tok or __import__("procai.bpe", fromlist=["BPETokenizer"])
                .BPETokenizer.load(tok_path)).encode(SEP_TEXT))
    jobs = []
    for side, path in (("train", train_tmp), ("val", val_tmp)):
        with open(path) as f:
            n_lines = sum(1 for _ in f)
        if n_lines == 0:
            continue
        chunk = (n_lines + workers - 1) // workers
        for idx in range(workers):
            a, b = idx * chunk, min(n_lines, (idx + 1) * chunk)
            if a >= b:
                continue
            jobs.append((path, tok_path, a, b, side, tmpdir, idx, sep))
    ctx = mp.get_context("spawn")
    counts = {}
    with ctx.Pool(workers) as pool:
        for side, idx, out, n_toks, n_docs in pool.imap_unordered(_tok_worker, jobs):
            counts[(side, idx)] = (out, n_toks, n_docs)
            print(f"  worker {side}/{idx}: {n_toks} toks", flush=True)
    n_tok_t = n_tok_v = 0
    for side, out_npy in (("train", out_prefix + "_train.npy"),
                          ("val", out_prefix + "_val.npy")):
        idxs = sorted(i for (s, i) in counts if s == side)
        if not idxs:
            onp.save(out_npy, onp.zeros(0, dtype=onp.int32))
            continue
        total = sum(counts[(side, i)][1] for i in idxs)
        # memmap concat: no 2x RAM peak (matters past ~1B tokens)
        out_mm = onp.lib.format.open_memmap(out_npy, mode="w+", dtype=onp.int32,
                                            shape=(total,))
        off = 0
        for i in idxs:
            part = onp.load(counts[(side, i)][0], mmap_mode="r")
            out_mm[off:off + len(part)] = part
            off += len(part)
            del part
        out_mm.flush()
        del out_mm
        if side == "train":
            n_tok_t = total
        else:
            n_tok_v = total
    for (s, i), (out, _, _) in counts.items():
        try:
            os.remove(out)
        except OSError:
            pass
    try:
        os.remove(train_tmp)
        os.remove(val_tmp)
        os.rmdir(tmpdir)
    except OSError:
        pass
    manifest = {
        "txt": os.path.relpath(txt_path),
        "tok": os.path.relpath(tok_path),
        "vocab": getattr(tok, "vocab_size", None),
        "val_pct": val_pct,
        "boundary": SEP_TEXT,
        "docs_train": n_doc_t,
        "docs_val": n_doc_v,
        "tokens_train": int(n_tok_t),
        "tokens_val": int(n_tok_v),
        "dtype": "int32",
        "max_tokens": max_tokens,
        "workers": workers,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(out_prefix + "_manifest.json", "w") as f:
        json.dump(manifest, f, indent=1)
    print(f"split-cache done in {time.time()-t0:.0f}s: "
          f"train={n_tok_t} toks/{n_doc_t} docs, val={n_tok_v} toks/{n_doc_v} docs",
          flush=True)
    return manifest


def split_paths(cache_prefix):
    """Trio paths for a prefix; all must exist to count as a frozen split."""
    return (cache_prefix + "_train.npy",
            cache_prefix + "_val.npy",
            cache_prefix + "_manifest.json")


def has_split(cache_prefix):
    return all(os.path.exists(p) for p in split_paths(cache_prefix))


def load_split(cache_prefix, mmap_train=False, vocab=None):
    """Returns (train_ids, val_ids, manifest); raises if trio incomplete.
    mmap_train: memory-map the (huge) train array instead of loading it
    (OOM guard: OS pages 4KB chunks on demand, RAM stays free).
    vocab: if given, assert manifest + ids agree with it (stale-cache guard)."""
    tr_p, va_p, ma_p = split_paths(cache_prefix)
    if not all(os.path.exists(p) for p in (tr_p, va_p, ma_p)):
        raise FileNotFoundError(f"incomplete frozen split for prefix {cache_prefix}")
    with open(ma_p) as f:
        manifest = json.load(f)
    if vocab is not None and manifest.get("vocab") is not None and manifest["vocab"] != vocab:
        raise ValueError(f"{ma_p}: vocab {manifest['vocab']} != tokenizer {vocab} (stale cache?)")
    train = onp.load(tr_p, mmap_mode="r" if mmap_train else None)
    val = onp.load(va_p)
    assert manifest["tokens_train"] == len(train), "train npy != manifest"
    assert manifest["tokens_val"] == len(val), "val npy != manifest"
    if vocab is not None:
        if int(train.max()) >= vocab or int(val.max()) >= vocab:
            raise ValueError(f"{cache_prefix}: ids exceed vocab {vocab} (stale cache?)")
    return train, val, manifest
