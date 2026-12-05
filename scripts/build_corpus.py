"""Corpus recipes for the raw jsonl/txt files in data/ - RECOVERED from logs/.

The commands that produced the v3 corpora were never committed; what survives is
the stream list and the per-part byte counts the collector printed. Each preset
below is rebuilt from that, and says what the logs could NOT tell
(the logs/*.log files are machine-local and not in git; the caps
below are the surviving record):

  mix_v2     logs/mix_v2.log + mix_v2_topup.log   (two runs onto the same file;
             the dedup sidecar data/mix_v2.txt.sha1set is what lets them stack)
  cosmo_v2   logs/cosmo_v2.log                     smollm-corpus cosmopedia-v2
  code_stack logs/code_stack.log                   bigcode/the-stack python (GATED:
             needs `huggingface-cli login` + accepted terms)
  code_swh   logs/code_swh.log                     the-stack-v2 via Software Heritage S3
  reasoning  logs/reasoning.log                    ONLY the GSM8K part is known

A rebuild is "same recipe", not "same bytes": the HF streams move, and the per-part
caps below are either exact (the part stopped at its cap) or a floor (the part ran
out first, so the real cap was >= the observed bytes). Do not expect to re-derive
`data/train_v3full_bpe_v3_12000` from this - treat a rebuild as a new lineage.
In particular mix_v2 run 1 RESUMED an already existing ~2.6 GB file whose origin
was never logged; from scratch the run-1 caps sum to 2.95 GB, so it stops early
("all streams exhausted/capped") well short of the 5000 MB target.

Usage:  .venv/bin/python scripts/build_corpus.py mix_v2 [--target_mb 7000]
        .venv/bin/python scripts/build_corpus.py --list
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

# (hf_id, config, cap_mb): a cap seen in the log as ~N.0 MB is exact; the rest are floors.
MIX_V2_RUN1 = (  # logs/mix_v2.log, target 5000 MB, resumed from a ~2.6 GB file
    ("HuggingFaceTB/finemath", "finemath-4plus", 700),        # observed 680.7 MB
    ("HuggingFaceTB/cosmopedia", "auto_math_text", 400),      # observed 378.2 MB
    ("HuggingFaceTB/cosmopedia", "khanacademy", 400),         # observed 0 in this run
    ("HuggingFaceTB/cosmopedia", "openstax", 100),            # observed 62.5 MB
    ("HuggingFaceTB/cosmopedia", "stanford", 400),            # exact: 400.0 MB
    ("code-search-net/code_search_net", None, 100),           # observed 77.8 MB
    ("mlfoundations/dclm-baseline-1.0", None, 700),           # exact: 700.0 MB
    ("HuggingFaceFW/fineweb-edu", None, 150),                 # observed 103.9 MB
)
MIX_V2_TOPUP = (  # logs/mix_v2_topup.log, target 7000 MB, stopped early (streams capped)
    ("code-search-net/code_search_net", None, 100),
    ("HuggingFaceTB/cosmopedia", "openstax", 400),            # exact: 400.0 MB
    ("HuggingFaceTB/cosmopedia", "wikihow", 400),             # exact: 400.0 MB
    ("HuggingFaceTB/cosmopedia", "web_samples_v2", 500),      # exact: 500.0 MB
    ("HuggingFaceFW/fineweb-edu", None, 150),
)

PRESETS = {
    "mix_v2": dict(kind="mix", path="data/mix_v2.txt", target_mb=7000, fmt="txt",
                   keep_newlines=False, runs=(MIX_V2_RUN1, MIX_V2_TOPUP)),
    "cosmo_v2": dict(kind="mix", path="data/cosmo_v2.jsonl", target_mb=1000, fmt="jsonl",
                     keep_newlines=False,
                     runs=((("HuggingFaceTB/smollm-corpus", "cosmopedia-v2", 1000),),)),
    "code_stack": dict(kind="mix", path="data/code_stack.jsonl", target_mb=2000, fmt="jsonl",
                       keep_newlines=True,  # indentation is the signal in code
                       runs=((("bigcode/the-stack", {"data_dir": "data/python"}, 2000),),)),
    "code_swh": dict(kind="swh", path="data/code_swh.jsonl", target_mb=2000),
    "reasoning": dict(kind="reasoning", path="data/reasoning.jsonl"),
}


def build_reasoning(path):
    """GSM8K solutions only. logs/reasoning.log records 7,459 GSM8K docs and then
    1,583,596 more of unrecorded origin (total 1,591,055) - that part cannot be
    rebuilt from anything in this repo, so this preset is deliberately incomplete."""
    import json
    from datasets import load_dataset
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path):
        raise SystemExit(f"{path} exists - move it aside first (appending would duplicate GSM8K docs)")
    n = 0
    with open(path, "a") as f:
        for split in ("train", "test"):
            for d in load_dataset("openai/gsm8k", "main", split=split):
                f.write(json.dumps({"text": d["question"].strip() + "\nAnswer: "
                                    + d["answer"].strip()}) + "\n")
                n += 1
    print(f"reasoning (GSM8K only) -> {path}: {n} docs appended; "
          f"the other ~1.58M docs of the original corpus have no recorded source")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("preset", nargs="?", choices=sorted(PRESETS))
    ap.add_argument("--target_mb", type=int, default=None, help="override the preset target")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    if args.list or not args.preset:
        for k, v in PRESETS.items():
            print(f"{k:11s} -> {v['path']}")
        return
    p = PRESETS[args.preset]
    if p["kind"] == "reasoning":
        build_reasoning(p["path"])
    elif p["kind"] == "swh":
        from procai.data import ensure_swh_code
        ensure_swh_code(p["path"], target_mb=args.target_mb or p["target_mb"])
    else:
        from procai.data import ensure_mix_dataset
        # Runs are applied in order onto the same file; the sha1 sidecar dedups across
        # them. Each run's target is the file size to reach, as the collector counts it.
        targets = [5000, p["target_mb"]] if len(p["runs"]) == 2 else [p["target_mb"]]
        for parts, tgt in zip(p["runs"], targets):
            ensure_mix_dataset(p["path"], target_mb=args.target_mb or tgt, parts=parts,
                               keep_newlines=p["keep_newlines"], fmt=p["fmt"])


if __name__ == "__main__":
    main()
