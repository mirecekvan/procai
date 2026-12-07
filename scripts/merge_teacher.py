"""Merge v4 teacher legs into one deduped file for the v3.2 mix.

Legs: data/attic/ab12_v4b.jsonl (A/B v4 leg, frozen) +
      data/attic/teacher_v4_full.jsonl (FULL v4 set, may be partial/still
      growing - copy-then-read, skip corrupt lines, dedup by prefix).

Why a script and not a one-off: the FULL file grows while the API trickles,
so the merge is re-run at freeze time (v4 arm, then full run). Reproducible
input -> reproducible mix. Output default is the path FULL_RUN.md expects.

  .venv/bin/python scripts/merge_teacher.py --out data/teacher_ds_v4.jsonl
"""
import argparse
import json
import shutil
import tempfile
import os


def load_leg(path, tag, copy_first=False):
    rows, corrupt = [], 0
    src = path
    tmp = None
    if copy_first:  # live file: snapshot so a trailing partial write can't race us
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".jsonl")
        tmp.close()
        shutil.copy(path, tmp.name)
        src = tmp.name
    try:
        with open(src) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    corrupt += 1
    finally:
        if tmp is not None:
            os.unlink(tmp.name)
    print(f"{tag}: {len(rows)} rows, {corrupt} corrupt skipped", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--legs", nargs="+",
                    default=["data/attic/ab12_v4b.jsonl",
                             "data/attic/teacher_v4_full.jsonl"],
                    help="later legs add rows; dedup by prefix keeps FIRST hit")
    ap.add_argument("--live_last", action="store_true",
                    help="copy-then-read the last leg (it is still growing)")
    ap.add_argument("--out", default="data/teacher_ds_v4.jsonl")
    args = ap.parse_args()

    seen, merged = set(), []
    for i, leg in enumerate(args.legs):
        for r in load_leg(leg, leg, copy_first=(args.live_last and i == len(args.legs) - 1)):
            p = r.get("prefix")
            if p in seen:
                continue
            seen.add(p)
            merged.append(r)
    strict = sum(1 for r in merged if r.get("strict") is not False)
    print(f"merged: {len(merged)} distinct prefixes ({strict} strict) -> {args.out}",
          flush=True)
    assert merged, "no teacher rows merged"
    with open(args.out, "w") as f:
        for r in merged:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
