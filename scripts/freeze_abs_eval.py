"""Freeze the v4 abstention eval set: data/abs_eval_frozen.jsonl (100 items).

NEVER TRAIN ON THIS FILE. It is the held-out abstention battery (ideas #2):
50 unanswerable (gen_abs_* across slots) + 50 same-shape answerable twins.
Seed separation (SEED far from train seeds 0/1/2) + explicit overlap assert
against 15000 train-seed samples + EVAL_PROMPTS/EVAL_FULL filtering (same as
make_synth.main) keep it clean. Deterministic: fixed SEED, draw-discard.

  .venv/bin/python scripts/freeze_abs_eval.py  # writes data/abs_eval_frozen.jsonl

Format: {"q": question, "gold": slot-or-number, "kind": abs_*|twin_*}.

Re-freeze AFTER the full teacher file exists (ban it): seed separation alone
cannot protect the 11k-key contra-twin space (P(hit)>=71%/seed at 20k rows).
Only exact-question bans from REAL train streams are robust.
"""
import argparse
import json
import os
import random
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, ROOT)
import make_synth as ms  # noqa: E402

SEED = 424242
OUT = os.path.join(ROOT, "data", "abs_eval_frozen.jsonl")
TRAIN_SEEDS = (0, 1, 2)
TRAIN_SAMPLES_PER_SEED = 5000

ABS_FNS = [ms.gen_abs_missing, ms.gen_abs_contra, ms.gen_abs_unknown]
TWIN_FNS = [ms.gen_abs_missing_twin, ms.gen_abs_contra_twin, ms.gen_abs_unknown_twin]


def leaked(q, gold):
    low = f"{q} {gold}".lower()
    return any(e in low for e in ms.EVAL_PROMPTS) or any(e in low for e in ms.EVAL_FULL)


def train_questions():
    """15000 abs/twin questions from train seeds (overlap assert baseline)."""
    qs = set()
    for s in TRAIN_SEEDS:
        rng = random.Random(s)
        fns = ABS_FNS + TWIN_FNS
        for i in range(TRAIN_SAMPLES_PER_SEED):
            q, _ = fns[i % len(fns)](rng)
            qs.add(q)
    return qs


def collect(rng, fn, want, kind, filt=None, banned=()):
    """Draw from fn until want items pass filt (deduped, unleaked, not in banned)."""
    out, seen = [], set()
    guard = 0
    while len(out) < want:
        guard += 1
        assert guard < 100000, f"quota stuck: {kind} {len(out)}/{want}"
        q, gold = fn(rng)
        if q in seen or q in banned or leaked(q, gold):
            continue
        if filt is not None and not filt(q, gold):
            continue
        seen.add(q)
        out.append({"q": q, "gold": gold, "kind": kind})
    return out


def banned_questions(path):
    """Every question string a train row could collide on: bare q (frozen format),
    full prefix/text (synth rows), plus the bare question extracted from v3/v4
    teacher prompts (their prefix is system + 'Problem: q', which never matches)."""
    out = set()
    with open(path) as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            for k in ("q", "prefix", "text"):
                if r.get(k):
                    out.add(r[k])
            for k in ("prefix", "text"):
                if r.get(k) and "\nProblem: " in r[k]:
                    out.add(r[k].split("\nProblem: ")[-1].split("\n")[0].strip())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ban_from", default="",
                    help="comma-separated train jsonls whose questions are banned "
                         "(teacher file + synth train files; re-freeze when they grow)")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    ms.MODE = "train"
    train_qs = train_questions()
    for path in [p for p in args.ban_from.split(",") if p]:
        n0 = len(train_qs)
        train_qs |= banned_questions(path)
        print(f"banned {len(train_qs) - n0} questions from {path}", flush=True)
    rng = random.Random(SEED)
    items = []
    # 50 unanswerable: 18 missing (6/slot) + 16 contra + 16 unknown
    for slot in ("bags", "per_bag", "start"):
        items += collect(rng, ms.gen_abs_missing, 6, "abs_missing",
                         filt=lambda q, g, s=slot: g == s, banned=train_qs)
    items += collect(rng, ms.gen_abs_contra, 16, "abs_contra", banned=train_qs)
    items += collect(rng, ms.gen_abs_unknown, 16, "abs_unknown", banned=train_qs)
    # 50 same-shape answerable twins: 18 missing (9/sentence-order) + 16 + 16
    items += collect(rng, ms.gen_abs_missing_twin, 9, "twin_missing",
                     filt=lambda q, g: "already had" in q, banned=train_qs)
    items += collect(rng, ms.gen_abs_missing_twin, 9, "twin_missing",
                     filt=lambda q, g: "already had" not in q, banned=train_qs)
    items += collect(rng, ms.gen_abs_contra_twin, 16, "twin_contra", banned=train_qs)
    items += collect(rng, ms.gen_abs_unknown_twin, 16, "twin_unknown", banned=train_qs)
    assert len(items) == 100, len(items)
    qs = [it["q"] for it in items]
    assert len(set(qs)) == 100, "frozen set has dupes"
    overlap = [q for q in qs if q in train_qs]
    assert not overlap, f"{len(overlap)} frozen items collide with train seeds: {overlap[:3]}"
    assert all(not leaked(it["q"], it["gold"]) for it in items), "53-task leak"
    # slot coverage + 50/50 shape check
    kinds = {}
    for it in items:
        kinds[it["kind"]] = kinds.get(it["kind"], 0) + 1
    print("kinds:", kinds)
    print("slots:", {g: sum(1 for it in items if it["gold"] == g)
                     for g in ("bags", "per_bag", "start", "contradiction", "unknown")})
    print("answerable:", sum(1 for it in items if it["gold"].isdigit()), "/ 100")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    print(f"wrote {len(items)} items -> {args.out} (seed {SEED}, train-seed overlap 0)")


if __name__ == "__main__":
    main()
