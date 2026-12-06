"""Build the no-CoT control arm for SFT pilots: same prefixes as a teacher set,
bare #### answer only (no reasoning steps). Tests the 'reasoning cliff'
(Pardesi 2026): do traces teach anything over answer-only SFT, or does CoT
degrade a 93M student? Same prompts + same row count as treatment, else size
confounds pedagogy (subsample the larger side at pilot time).

  .venv/bin/python scripts/make_answer_only.py --in data/teacher_ds_v4.jsonl --out data/ctrl_answer_only.jsonl
"""
import argparse
import json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    n, skipped = 0, 0
    with open(args.out, "w") as f:
        for line in open(args.inp):
            r = json.loads(line)
            assert r["text"].startswith(r.get("prefix", "")), "prefix must head text"
            trace = r["text"][len(r.get("prefix", "")):]
            lines = [l for l in trace.strip().splitlines() if l.strip()]
            if not lines or not lines[-1].startswith("#### "):
                skipped += 1  # kept rows always end in ####; anything else is corrupt input
                continue
            f.write(json.dumps({"text": r["prefix"] + lines[-1] + "\n", "prefix": r["prefix"],
                                "pass_rate": r.get("pass_rate", 1.0), "source": r.get("source", "?")}) + "\n")
            n += 1
    print(f"wrote {n} answer-only rows -> {args.out} (skipped {skipped})")


if __name__ == "__main__":
    main()
