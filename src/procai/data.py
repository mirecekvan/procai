"""Data: FineWeb-Edu HQ + top-tier mix (DCLM / Cosmopedia; Nemotron-CC gated out)."""
import hashlib
import json
import os
import time

FINEWEB_EDU = "HuggingFaceFW/fineweb-edu"


def _doc_hash(text):
    """Stable content hash (Python hash() is salted per-process -> useless
    for dedup across append-mode collection runs)."""
    return hashlib.sha1(text.encode("utf-8", "ignore")).hexdigest()


def ensure_swh_code(path="data/code_swh.jsonl", target_mb=2000, langs=("Python",),
                    workers=16, min_len=800):
    """Code from the-stack-v2 metadata + Software Heritage S3 blobs.

    v2 rows carry no content (only blob_id); contents live in the public SWH
    S3 bucket (anonymous read works, no AWS account needed). Per-file HTTPS
    fetch in a thread pool; filters vendor/generated files (v1 cannot).
    Output: jsonl with newlines preserved (same contract as keep_newlines).
    Slower than v1 streaming (~hours per GB) but near-deduped + permissive.
    """
    import gzip
    import json as _json
    from concurrent.futures import ThreadPoolExecutor
    from datasets import load_dataset

    try:
        import boto3
        from botocore import UNSIGNED
        from botocore.config import Config
    except ImportError:
        raise SystemExit("pip install boto3 for the SWH code fetcher (see docs/TRAINING.md Setup)")

    os.makedirs(os.path.dirname(path), exist_ok=True)
    have = os.path.getsize(path) if os.path.exists(path) else 0
    if have > target_mb * 1e6 * 0.9:
        return path
    s3 = boto3.client("s3", config=Config(signature_version=UNSIGNED,
                                          max_pool_connections=workers * 2))

    def fetch(row):
        try:
            o = s3.get_object(Bucket="softwareheritage",
                              Key="content/" + row["blob_id"])
            raw = o["Body"].read()
            try:
                raw = gzip.decompress(raw)
            except OSError:
                pass
            return raw.decode(row.get("src_encoding") or "utf-8", "ignore")
        except Exception:
            return ""

    seen = _load_seen(path)
    kept, total, size = 0, 0, have
    target = int(target_mb * 1e6)
    with open(path, "a" if have else "w") as f, \
            open(path + ".sha1set", "a") as hf, \
            ThreadPoolExecutor(max_workers=workers) as pool:
        for lang in langs:
            if size >= target:
                break
            try:
                ds = load_dataset("bigcode/the-stack-v2", name=lang,
                                  split="train", streaming=True)
                print(f"  swh stream OK: {lang}", flush=True)
            except Exception as e:
                print(f"  swh stream SKIP {lang}: {str(e)[:120]}", flush=True)
                continue
            batch = []
            def flush():
                nonlocal kept, total, size
                for text in pool.map(fetch, batch):
                    total += 1
                    text = text.strip()
                    if len(text) < min_len:
                        continue
                    lines = [ln.rstrip() for ln in text.split("\n")]
                    out, blanks = [], 0
                    for ln in lines:
                        if ln.strip():
                            blanks = 0
                            out.append(ln)
                        elif blanks < 1:
                            blanks += 1
                            out.append("")
                    text = "\n".join(out).strip()
                    if len(text) < min_len:
                        continue
                    h = _doc_hash(text)
                    if h in seen:
                        continue
                    seen.add(h)
                    hf.write(h + "\n")
                    f.write(_json.dumps({"text": text}) + "\n")
                    size += len(text) + 2
                    kept += 1
                    if kept % 500 == 0:
                        print(f"  kept {kept} docs, {size/1e6:.0f}/{target_mb} MB",
                              flush=True)
                    if size >= target:
                        return True
                return False
            for doc in ds:
                if size >= target:
                    break
                if doc.get("is_vendor") or doc.get("is_generated"):
                    continue
                if (doc.get("length_bytes") or 0) < min_len:
                    continue
                batch.append(doc)
                if len(batch) >= workers * 4:
                    if flush():
                        batch = []
                        break
                    batch = []
            if batch and size < target:
                flush()
    print(f"SWH -> {path}: {kept}/{total} docs, {size/1e6:.0f} MB")
    return path


def _load_seen(path):
    """Hashes collected in previous runs (sidecar file) -> dedup survives restarts."""
    seen = set()
    sp = path + ".sha1set"
    if os.path.exists(sp):
        with open(sp) as f:
            for line in f:
                line = line.strip()
                if line:
                    seen.add(line)
        print(f"  loaded {len(seen)} known hashes from {sp}", flush=True)
    return seen


def _check_params(path, params):
    """Warn if path was collected with different params (stale-dataset guard)."""
    import json as _js
    cur = _js.dumps(params, sort_keys=True)
    mp = path + ".params.json"
    if os.path.exists(path) and os.path.exists(mp) and open(mp).read() != cur:
        print(f"WARNING: {path} was collected with different params "
              f"({open(mp).read()} vs {cur}) - delete it to re-collect")


def _write_params(path, params):
    import json as _js
    with open(path + ".params.json", "w") as f:
        f.write(_js.dumps(params, sort_keys=True))


def ensure_fineweb_edu(path="data/fineweb_edu.txt", target_mb=30, min_score=3,
                       min_len=800):
    """Stream FineWeb-Edu (modern, educationally filtered web English).

    Keeps only docs with quality score >= min_score until target_mb
    of text is collected. Skips download if file already exists.
    Quality filters: min length, whitespace normalization, exact-dedup
    (hash of normalized text). Needs: pip install datasets
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    _check_params(path, {"min_score": min_score, "target_mb": target_mb})
    if os.path.exists(path) and os.path.getsize(path) > target_mb * 1e6 * 0.9:
        return path
    from datasets import load_dataset
    ds = load_dataset(FINEWEB_EDU, split="train", streaming=True)
    have = os.path.getsize(path) if os.path.exists(path) else 0
    kept, total, size, bad_score = 0, 0, have, 0
    target = int(target_mb * 1e6)
    # append mode: previous run may have collected part with same filters
    mode = "a" if os.path.exists(path) else "w"
    seen = _load_seen(path)
    with open(path, mode) as f, open(path + ".sha1set", mode) as hf:
        for doc in ds:
            total += 1
            score = doc.get("int_score", doc.get("score", None))
            try:
                ok = score is not None and float(score) >= min_score
            except (TypeError, ValueError):
                ok = False
                bad_score += 1
            if not ok:
                continue
            text = (doc.get("text") or "").strip()
            if len(text) < min_len:  # skip stubs / navbars / thin pages
                continue
            text = " ".join(text.split())  # collapse boilerplate whitespace
            if len(text) < min_len:
                continue
            h = _doc_hash(text)
            if h in seen:  # exact dedup (incl. previous runs)
                continue
            seen.add(h)
            hf.write(h + "\n")
            f.write(text + "\n\n")
            size += len(text) + 2
            kept += 1
            if kept % 500 == 0:
                print(f"  kept {kept}/{total} docs, {size/1e6:.1f}/{target_mb} MB", flush=True)
            if size >= target:
                break
    print(f"FineWeb-Edu -> {path}: {kept}/{total} docs, {size/1e6:.1f} MB, {bad_score} dropped (bad score)")
    _write_params(path, {"min_score": min_score, "target_mb": target_mb})
    return path


def ensure_best_dataset(path="data/fineweb_edu_hq.txt", target_mb=80, min_score=4):
    """Best single-source CPU-LM dataset: FineWeb-Edu, strict filters.

    min_score=4 keeps only top educational value docs, min_len=800 drops
    stubs, dedup drops copies. 80 MB ~ 20M BPE tokens, plenty for pilot scale (v3 is 93M on 2B tokens).
    NOTE: per HF FinePhrase ablation, DCLM and Nemotron synthetic rank above
    FineWeb-Edu-HQ. For the best mix see ensure_mix_dataset() below.
    """
    return ensure_fineweb_edu(path, target_mb=target_mb, min_score=min_score)


def _doc_text(doc):
    """First long string field (datasets use different schemas: text/content/...)."""
    t = doc.get("text")
    if isinstance(t, str) and len(t) > 200:
        return t
    for v in doc.values():
        if isinstance(v, str) and len(v) > 200:
            return v
    return ""


def ensure_mix_dataset(path="data/mix_best.txt", target_mb=100, parts=None,
                       keep_newlines=False, fmt="txt", min_len=800):
    """Best-quality mix (FinePhrase ranking): DCLM + Cosmopedia configs +
    a slice of FineWeb-Edu HQ (keeps some in-distribution text so a switch
    mid-training doesn't spike). Streaming, round-robin, shared quality
    filters: min_len, whitespace collapse, exact dedup.
    parts: ((hf_id, config, cap_mb), ...) - caps may exceed target_mb; the
    first sources to deliver win, dead streams are simply skipped.
    (Nemotron-CC omitted: gated on the Hub. DCLM ranks #1 anyway.)
    Extended part form: (hf_id, config, cap_mb, (field, value)) keeps only
    docs with doc[field] == value (e.g. ('language', 'python')).
    config may be a dict -> passed as **kw (e.g. {'data_dir': ...}).
    keep_newlines: for code - preserve \n and indentation (only strip trailing
    spaces and collapse 3+ blank lines). Default collapses all whitespace,
    which destroys Python indentation.
    fmt="jsonl": one JSON doc per line (required with keep_newlines, since
    code contains blank lines that would break \\n\\n splitting).
    Needs: pip install datasets.
    """
    if parts is None:
        parts = (("mlfoundations/dclm-baseline-1.0", None, 50),
                 ("HuggingFaceTB/cosmopedia", "stories", 12),
                 ("HuggingFaceTB/cosmopedia", "web_samples_v2", 10),
                 ("HuggingFaceTB/cosmopedia", "khanacademy", 6),
                 ("HuggingFaceTB/cosmopedia", "openstax", 6),
                 ("HuggingFaceTB/cosmopedia", "stanford", 6),
                 ("HuggingFaceTB/cosmopedia", "wikihow", 5),
                 ("HuggingFaceTB/cosmopedia", "auto_math_text", 5),
                 ("HuggingFaceFW/fineweb-edu", None, 15))
    from datasets import load_dataset
    os.makedirs(os.path.dirname(path), exist_ok=True)
    have = os.path.getsize(path) if os.path.exists(path) else 0
    _check_params(path, {"parts": [list(p) for p in parts], "target_mb": target_mb, "fmt": fmt})
    if have > target_mb * 1e6 * 0.9:
        return path
    streams = []
    conds = []
    for part in parts:
        hf_id, cfg = part[0], part[1]
        conds.append(part[3] if len(part) > 3 else None)
        try:
            if cfg is None:
                kw = {}
            elif isinstance(cfg, dict):
                kw = cfg
            else:
                kw = {"name": cfg}
            ds = load_dataset(hf_id, split="train", streaming=True, **kw)
            streams.append(iter(ds))
            print(f"  stream OK: {hf_id} [{cfg}]", flush=True)
        except Exception as e:
            print(f"  stream SKIP {hf_id} [{cfg}]: {str(e)[:120]}", flush=True)
            streams.append(None)
    target = int(target_mb * 1e6)
    caps = [int(part[2] * 1e6) for part in parts]
    got = [0] * len(parts)
    seen = _load_seen(path)
    kept, total, bad_score = 0, 0, 0
    fw_min = 4  # score filter applies to the fineweb-edu part only
    with open(path, "a" if have else "w") as f, open(path + ".sha1set", "a") as hf:
        while sum(got) + have < target:
            progressed = False
            for pi, it in enumerate(streams):
                if sum(got) + have >= target:
                    break
                if it is None or got[pi] >= caps[pi]:
                    continue
                doc = None
                for attempt in range(4):  # transient net errors must not kill the stream
                    try:
                        doc = next(it)
                        break
                    except StopIteration:
                        streams[pi] = None
                        break
                    except Exception as e:
                        if attempt == 3:
                            print(f"  stream {parts[pi][0]} error persists, skipping round: {str(e)[:100]}",
                                  flush=True)
                        else:
                            time.sleep(2 ** attempt)
                if doc is None:
                    continue
                progressed = True
                total += 1
                cond = conds[pi]
                if cond is not None and doc.get(cond[0]) != cond[1]:
                    continue
                if "fineweb-edu" in parts[pi][0]:
                    try:
                        score = doc.get("int_score", doc.get("score", None))
                        if score is None or float(score) < fw_min:
                            continue
                    except (TypeError, ValueError):
                        bad_score += 1
                        continue
                raw_text = _doc_text(doc).strip()
                if keep_newlines:
                    lines = [ln.rstrip() for ln in raw_text.split("\n")]
                    text, blanks = [], 0
                    for ln in lines:
                        if ln.strip():
                            blanks = 0
                            text.append(ln)
                        elif blanks < 1:
                            blanks += 1
                            text.append("")
                    text = "\n".join(text).strip()
                else:
                    text = " ".join(raw_text.split())
                if len(text) < min_len:
                    continue
                h = _doc_hash(text)
                if h in seen:
                    continue
                seen.add(h)
                hf.write(h + "\n")
                if fmt == "jsonl":
                    line = json.dumps({"text": text}) + "\n"
                    f.write(line)
                    got[pi] += len(line.encode("utf-8"))
                else:
                    f.write(text + "\n\n")
                    got[pi] += len(text) + 2
                kept += 1
                if kept % 500 == 0:
                    print(f"  kept {kept} docs, {(sum(got)+have)/1e6:.1f}/{target_mb} MB {got}",
                          flush=True)
            if not progressed:
                print("  all streams exhausted/capped, stopping early", flush=True)
                break
    _write_params(path, {"parts": [list(p) for p in parts], "target_mb": target_mb, "fmt": fmt})
    print(f"MIX -> {path}: {kept}/{total} docs, {(sum(got)+have)/1e6:.1f} MB per-part {got}, "
          f"{bad_score} dropped (bad score)")
    return path
