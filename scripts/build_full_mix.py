"""Build the v3.2 full-run SFT mix: teacher traces + recall rows + replay.

Teacher rows are rare and precious (~10^2) vs recall/replay (~10^4): without
upsampling they drown (1.5% of rows). Repeat them to --teacher_frac of the mix
(default 0.25); weight_hard in sft.py then 2x's the hard ones on top.
--strict_only drops teacher rows with strict:false (TIER-2 fallback).

Recall rows use a FRESH seed (the pilot already trained on seed 5) and replay
a fresh reservoir. Column-trace rows are deliberately EXCLUDED (Tuesday scope:
LEDGER work-mode + memory, not a second trace dialect).

  .venv/bin/python scripts/build_full_mix.py --teacher data/teacher_ds_v4.jsonl \\
      --out data/full_mix.jsonl --n_recall 16000 --n_replay 4000
"""
import argparse
import json
import random
import subprocess
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True, help="teacher traces jsonl (v4)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_recall", type=int, default=16000)
    ap.add_argument("--n_replay", type=int, default=4000)
    ap.add_argument("--teacher_frac", type=float, default=0.25)
    ap.add_argument("--strict_only", action="store_true")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--replay_src", default="data/mix_v2.jsonl")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    teacher = [json.loads(l) for l in open(args.teacher)]
    if args.strict_only:
        teacher = [r for r in teacher if r.get("strict") is not False]
    assert teacher, "no teacher rows (strict_only ate everything?)"
    print(f"teacher: {len(teacher)} rows", flush=True)

    recall_path = "/tmp/opencode/recall_full.jsonl"
    subprocess.run([sys.executable, "scripts/make_synth.py", "--profile", "recall",
                    "--n", str(args.n_recall), "--seed", str(args.seed),
                    "--out", recall_path], check=True)
    recall = [json.loads(l) for l in open(recall_path)]

    res, n = [], 0
    with open(args.replay_src) as f:
        for line in f:
            n += 1
            if len(res) < args.n_replay:
                res.append(line)
            elif (j := rng.randrange(n)) < args.n_replay:
                res[j] = line
    replay = [{"text": json.loads(l)["text"]} for l in res]
    print(f"replay: {len(replay)} rows from {n}", flush=True)

    base = len(recall) + len(replay)
    n_teacher = int(base * args.teacher_frac / (1 - args.teacher_frac))
    reps = [teacher[i % len(teacher)] for i in range(n_teacher)]
    rng.shuffle(reps)
    rows = recall + replay + reps
    rng.shuffle(rows)
    with open(args.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"mixed {len(rows)} rows -> {args.out} "
          f"(teacher {len(reps)}x{len(reps)/len(teacher):.1f}, recall {len(recall)}, "
          f"replay {len(replay)})", flush=True)


if __name__ == "__main__":
    main()
