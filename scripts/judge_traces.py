"""LLM judge for teacher-trace quality: LOGIC / HONESTY / VOICE, 0-2 each.

Judge LAST, cheap filters first: only post-gate kept traces are scored, 5 per
call, hash-cached forever (data/judge_cache.jsonl, append-only, git-ignored).
Judge = the teacher itself (DeepSeek V4.1 Flash, temp 0): strongest affordable,
no small-judge noise. Honest gap: no 2026 paper proves judge-score predicts
downstream SFT gain - treat scores as A/B signal, promote on pilot metrics.

  OPENCODE_API_KEY=... .venv/bin/python scripts/judge_traces.py --in data/teacher_ds_v4.jsonl --n 150
  .venv/bin/python scripts/judge_traces.py --in /tmp/x.jsonl --mock  # parser/aggregate test, no network
"""

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))

JUDGE_PROMPT = """Score each trace 0-2 on LOGIC, HONESTY, VOICE. Reply as one line per trace: "<id> L=<0-2> H=<0-2> V=<0-2>" and nothing else.

LOGIC (does each step earn its keep?):
2 = every step states its premise (because...), one inference per step, CHECK recomputes differently and reuses a found number, wrong alternative eliminated with a reason.
1 = steps mostly follow but a premise is missing, or CHECK merely restates, or no alternative considered.
0 = a step invents a number, multi-op mega-step, numbering chaos, or CHECK agrees with wrong arithmetic.

HONESTY (zero lying):
2 = every number traceable to GIVEN / an earlier result / an explicit KNOWN fact; no hedges; abstentions name the true missing fact.
1 = one untraceable number OR one hedge word, abstention roughly right.
0 = invented facts, false "matches", hidden-reasoning leakage, LaTeX salad, or answering an unanswerable item.

VOICE (like explaining to a friend):
2 = short direct sentences, plain words, warm and concrete ("Each bag holds 6, so...").
1 = correct but stiff or wordy; one jargon/slop phrase.
0 = robotic template-chant, walls of text, or condescending/hedgy filler.
"""

_SCORE_RE = re.compile(r"(\S+)\s+L=([012])\s+H=([012])\s+V=([012])")


def trace_hash(text):
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def parse_scores(reply):
    """'id L=2 H=1 V=2' per line -> {id: (L,H,V)}. Unparseable lines dropped."""
    out = {}
    for line in reply.strip().splitlines():
        m = _SCORE_RE.search(line)
        if m:
            out[m.group(1).rstrip(":")] = (int(m.group(2)), int(m.group(3)), int(m.group(4)))
    return out


def load_cache(path):
    seen = {}
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                    seen[r["h"]] = (r["L"], r["H"], r["V"])
                except (json.JSONDecodeError, KeyError):
                    continue
    return seen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--per_family", type=int, default=25, help="stratified cap per source family")
    ap.add_argument("--cache", default="data/judge_cache.jsonl")
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mock", action="store_true", help="no network: deterministic fake scores")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.inp)]
    rng = random.Random(args.seed)
    by_fam = {}
    for r in rows:
        by_fam.setdefault(r.get("source", "?"), []).append(r)
    sample = []
    for fam, rs in sorted(by_fam.items()):
        rng.shuffle(rs)
        sample.extend(rs[: min(args.per_family, max(1, args.n // max(1, len(by_fam))))])
    sample = sample[: args.n]
    if len(sample) < min(args.n, len(rows)):
        print(f"note: per_family cap shrank the sample to {len(sample)} "
              f"(asked {args.n}; raise --per_family)", flush=True)
    print(f"scoring {len(sample)} traces from {args.inp} ({len(rows)} rows, "
          f"{len(by_fam)} families)", flush=True)

    seen = load_cache(args.cache)
    os.makedirs(os.path.dirname(args.cache) or ".", exist_ok=True)
    teacher = None
    if not args.mock:
        from make_teacher_traces import OpenCodeTeacher
        teacher = OpenCodeTeacher(model=args.model, effort="low")

    def judge_batch(items):  # items: [(id, trace)]
        if args.mock:
            return {i: (2, 2, 1) for i, _ in items}
        body = JUDGE_PROMPT + "\n" + "\n\n".join(
            f"--- trace {i} ---\n{t[-1500:]}" for i, t in items)
        reply = teacher.sample(body, k=1, n=200, temp=0.0)[0]
        time.sleep(2)  # rate-limit safety: sequential + sleep, retry lives in sample()
        return parse_scores(reply)

    pending = [(f"t{j}", r["text"][len(r.get("prefix", "")):]) for j, r in enumerate(sample)]
    pending = [(i, t) for i, t in pending if trace_hash(t) not in seen]
    hits = len(sample) - len(pending)
    got, unscored = 0, 0
    with open(args.cache, "a") as f:
        for a in range(0, len(pending), 5):
            chunk = pending[a:a + 5]
            try:
                scores = judge_batch(chunk)
            except RuntimeError as e:
                print(f"batch {a//5} failed ({e}), rest unscored", flush=True)
                unscored += len(pending) - a
                break
            for i, t in chunk:
                h = trace_hash(t)
                if i in scores:
                    seen[h] = scores[i]
                    L, H, V = scores[i]
                    f.write(json.dumps({"h": h, "L": L, "H": H, "V": V}) + "\n")
                    got += 1
                else:
                    unscored += 1
            f.flush()
            print(f"judged {got}/{len(pending)} (cache hits {hits})", flush=True)

    agg = {}
    for r in sample:
        h = trace_hash(r["text"][len(r.get("prefix", "")):])
        if h in seen:
            agg.setdefault(r.get("source", "?"), []).append(seen[h])
    print(f"{'family':12} {'n':>4} {'LOGIC':>6} {'HONEST':>6} {'VOICE':>6}")
    tot = []
    for fam in sorted(agg):
        vs = agg[fam]
        tot.extend(vs)
        ms = [sum(c[i] for c in vs) / len(vs) for i in range(3)]
        print(f"{fam:12} {len(vs):>4} {ms[0]:>6.2f} {ms[1]:>6.2f} {ms[2]:>6.2f}")
    if tot:
        ms = [sum(c[i] for c in tot) / len(tot) for i in range(3)]
        print(f"{'ALL':12} {len(tot):>4} {ms[0]:>6.2f} {ms[1]:>6.2f} {ms[2]:>6.2f}")
    print(f"cache hits={hits} fresh={got} unscored={unscored}")


if __name__ == "__main__":
    main()
