"""S2 Modular Audit: residue-checksum heads + EXACT host-side rejection.

Why this is not a learned verifier (ICLR-2026 T1 lesson, docs/ARCH_V4.md S2):
the head only predicts a LOW-ENTROPY function of the answer (its residue), and
the part that is actually hard -- recomputing the checksum of a candidate -- is
three lines of exact Python in this file. Nothing here learns whether a
candidate is right; the CHECK is EXECUTED, never imitated.

Two linear heads (~13k params at d=640, 0.01% of a 93M model):
  m^ : digit-sum(answer) mod 9   (9-way)  catches single-digit slips (~8/9; the
                                        0<->9 slip changes the sum by 9 = 0)
  n^ : answer mod 11             (11-way) catches transpositions (10 == -1 mod 11,
                                        so swapping adjacent digits changes the
                                        value while the digit sum is untouched)
Both are functions of the PROBLEM alone when read at the last prompt position:
digit-sum(a*b) mod 9 == (a mod 9)(b mod 9) mod 9, so the head never needs the
answer, only the operands' residues (a 9x9 / 11x11 table). That is why
P(residue|question) is easier than P(answer|question), and why a head can be
right exactly where the emitted digits are wrong -- the only signal no SFT loss
provides, and the thing that buys "refuse your own wrong digits" at test time.

Integration (parent): the heads take HIDDEN STATES, so attaching them to a
ProcLM/ProcLMv2 needs NO model edit:

    from procai.audit import ResidueHeads, digit_sum_ok, trunk_forward, read_at
    heads = ResidueHeads(d)
    m_logits, n_logits = heads(h_block8, h_block10)   # or heads(h_final)
    ok = digit_sum_ok(cand_ids, m_logits.argmax(), n_logits.argmax(),
                      digit_of=my_digit_map)

`trunk_forward()` is the convenience that runs the trunk block-by-block and
hands back any block outputs (used by scripts/s2_tiny.py).
"""

import random

import torch
import torch.nn as nn
import torch.nn.functional as F

MOD9, MOD11 = 9, 11


# ---------------------------------------------------------------- host side ---
# Everything below is exact integer arithmetic. No torch, no learning.

def digit_sum(value):
    """Exact decimal digit sum of an integer (host arithmetic)."""
    return sum(int(c) for c in str(abs(int(value))))


def residue_targets(value):
    """(m target, n target) of an integer answer: digit-sum mod 9, value mod 11.

    These are the head labels AND what the host check recomputes on a candidate,
    so training labels and test-time rejection cannot drift apart.
    """
    v = int(value)
    return digit_sum(v) % MOD9, v % MOD11


def _default_digit_of(tok):
    """Tiny-symbolic default: token id 1..10 is digit 0..9, anything else is not
    a digit. A real tokenizer MUST pass its own digit_of."""
    if isinstance(tok, str):
        return tok if tok.isdigit() else None
    return tok - 1 if 1 <= tok <= 10 else None


def parse_digits(candidate, digit_of=None):
    """Leading digit run of a candidate as a string ('' when it has no digits).

    candidate: iterable of token ids, or a plain string.
    digit_of(tok) -> digit value (int 0-9), a digit string ("27" for a
    multi-digit BPE token), or None for a non-digit token. The run stops at the
    first non-digit, exactly like the direct-mode answer parser in pv_tiny.
    """
    digit_of = digit_of or _default_digit_of
    out = []
    if isinstance(candidate, str):
        for ch in candidate:
            if not ch.isdigit():
                break
            out.append(ch)
        return "".join(out)
    for tok in candidate:
        v = digit_of(tok)
        if v is None:
            break
        out.append(str(v))
    return "".join(out)


def m9_ok(candidate, m, digit_of=None):
    """mod-9 half of the audit: digit-sum(candidate) mod 9 == m."""
    s = parse_digits(candidate, digit_of)
    return bool(s) and digit_sum(s) % MOD9 == int(m)


def n11_ok(candidate, n, digit_of=None):
    """mod-11 half of the audit: value(candidate) mod 11 == n."""
    s = parse_digits(candidate, digit_of)
    return bool(s) and int(s) % MOD11 == int(n)


def digit_sum_ok(candidate, m, n, digit_of=None):
    """EXACT host-side audit of ONE candidate -> bool.

    candidate: token ids (or a digit string) of a generated answer.
    m: predicted digit-sum residue (0..8); n: predicted value residue (0..10).
    True iff the candidate's digit-sum mod 9 == m AND its value mod 11 == n.
    A candidate with no digits never passes (an empty answer is not a survivor).
    """
    return m9_ok(candidate, m, digit_of) and n11_ok(candidate, n, digit_of)


def audit_candidates(candidates, m, n, digit_of=None):
    """Row-wise digit_sum_ok over a list of candidates -> list[bool]."""
    return [digit_sum_ok(c, m, n, digit_of) for c in candidates]


def select_survivor(candidates, scores, m, n, fallback=0, digit_of=None):
    """Best-of-k WITH rejection: keep the candidates that pass the host check,
    rank the survivors by `scores` (higher = better, e.g. total logprob); if
    nothing survives, return `fallback` (the greedy index). No voting anywhere.

    Returns (chosen_index, n_survivors).
    """
    keep = [i for i, c in enumerate(candidates)
            if digit_sum_ok(c, m, n, digit_of)]
    if not keep:
        return fallback, 0
    return max(keep, key=lambda i: scores[i]), len(keep)


def catch_rates(digits=4, trials=4000, seed=0):
    """EXACT catch rate of the host audit under PERFECT heads = mechanism ceiling.

    Reported per check, because the two residues are NOT redundant:
      slip  (one digit replaced by a different digit): mod-11 alone catches ALL of
            them ((d'-d)*10^i is never 0 mod 11 for d' != d). mod-9 alone misses
            only when the digit sum changes by +-9, i.e. the 0<->9 pair, which a
            random replacement hits ~2% of the time (not 1/9: the 89% figure
            assumes a uniform digit-sum delta) -> ~0.98, joint ~1.0.
      transp (two ADJACENT digits swapped, digits differ): the digit sum is
            unchanged, so mod-9 is completely blind; mod-11 catches every real
            swap (the value moves by 9*(d1-d2)*10^j, never 0 mod 11).
      slip2 (two digits replaced): missed only when the changes cancel mod 9 AND
            mod 11 at once.
      gold: PASS rate, must be 1.0 (this is the false-reject ceiling).
    Rates are over the corrupted candidates actually generated (a "swap" of two
    equal digits is not a corruption and is not counted).
    """
    rng = random.Random(seed)
    keys = ("slip", "transp", "slip2", "gold")
    hit = {k: {"m9": 0, "n11": 0, "joint": 0, "n": 0} for k in keys}
    for _ in range(trials):
        v = rng.randint(10 ** (digits - 1), 10 ** digits - 1)
        s = str(v)
        m, n = residue_targets(v)
        i = rng.randrange(digits)
        d = rng.choice([c for c in range(10) if c != int(s[i])])
        slip = s[:i] + str(d) + s[i + 1:]
        j = rng.randrange(digits - 1)
        t = list(s)
        t[j], t[j + 1] = t[j + 1], t[j]
        transp = "".join(t)
        i2 = rng.choice([x for x in range(digits) if x != i])
        d2 = rng.choice([c for c in range(10) if c != int(s[i2])])
        slip2 = s[:i] + str(d) + s[i + 1:i2] + str(d2) + s[i2 + 1:]
        for key, cand in (("gold", s), ("slip", slip), ("transp", transp),
                          ("slip2", slip2)):
            if key != "gold" and cand == s:
                continue  # a "swap" of equal digits is not a corruption
            h = hit[key]
            h["n"] += 1
            # gold is reported as a PASS rate (the false-reject ceiling), the
            # corruptions as CATCH (reject) rates
            sgn = 1 if key == "gold" else -1
            h["m9"] += m9_ok(cand, m) if sgn > 0 else not m9_ok(cand, m)
            h["n11"] += n11_ok(cand, n) if sgn > 0 else not n11_ok(cand, n)
            h["joint"] += (digit_sum_ok(cand, m, n) if sgn > 0
                           else not digit_sum_ok(cand, m, n))
    return {k: {c: v[c] / max(1, v["n"]) for c in ("m9", "n11", "joint")}
            for k, v in hit.items()}


def selftest():
    """Host-side unit check of the audit's arithmetic (cheap, exact, no model).

    Asserts the properties the whole design rests on: gold always passes, mod-11
    catches every real adjacent transposition while mod-9 is blind to them,
    mod-9 alone catches ~98% of single-digit slips (the 0<->9 pair is the only
    miss) and the joint audit catches strictly more, and a digit-less candidate
    never passes.
    """
    r = catch_rates(digits=4, trials=4000, seed=0)
    assert r["gold"] == {"m9": 1.0, "n11": 1.0, "joint": 1.0}, r
    assert r["transp"]["n11"] == 1.0 and r["transp"]["m9"] == 0.0, r
    assert 0.95 <= r["slip"]["m9"] <= 1.0, r
    assert r["slip"]["n11"] == 1.0, r
    assert r["slip"]["joint"] >= r["slip"]["m9"], r   # joint is never weaker
    assert r["slip2"]["joint"] < r["slip"]["joint"], r  # two-digit slips are harder
    assert digit_sum_ok([11, 12], 0, 0) is False       # no digits -> rejected
    assert digit_sum_ok("62", *residue_targets(62)) is True
    assert digit_sum_ok("71", *residue_targets(63)) is False  # 9x7 -> 71 class
    assert digit_sum_ok("36", *residue_targets(63)) is False  # transposition of 63
    assert digit_sum_ok("63", *residue_targets(63)) is True
    return r


# --------------------------------------------------------------- model side ---

class ResidueHeads(nn.Module):
    """m^ (9-way) + n^ (11-way) linear residue heads, attachable to ANY block output.

    forward(h_m, h_n=None): h_m feeds m^, h_n feeds n^ (default: the same tensor,
    i.e. both heads on one block output). Shapes [..., d] -> ([..., 9], [..., 11]).
    Depth-separated placements (ARCH_V4 S2 amendment: m^ at block 8, n^ at block
    10 of the 16-block v4 config) are just two different hidden states.
    """

    def __init__(self, d, bias=True, hidden=0):
        super().__init__()
        def head(n):
            if hidden:
                return nn.Sequential(nn.Linear(d, hidden), nn.SiLU(),
                                     nn.Linear(hidden, n, bias=bias))
            return nn.Linear(d, n, bias=bias)
        self.m9 = head(MOD9)
        self.n11 = head(MOD11)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, h_m, h_n=None):
        if h_n is None:
            h_n = h_m
        return self.m9(h_m), self.n11(h_n)

    def predict(self, h_m, h_n=None):
        """argmax residues -> (m, n) int64 tensors."""
        ml, nl = self.forward(h_m, h_n)
        return ml.argmax(-1), nl.argmax(-1)

    def loss(self, h_m, h_n, m_tgt, n_tgt):
        """(CE_m, CE_n) over a batch of read positions; targets are int64."""
        ml, nl = self.forward(h_m, h_n)
        return (F.cross_entropy(ml.reshape(-1, MOD9), m_tgt.reshape(-1)),
                F.cross_entropy(nl.reshape(-1, MOD11), n_tgt.reshape(-1)))


def trunk_forward(model, ids, read_blocks=()):
    """Run a ProcLM/ProcLMv2 trunk block-by-block, returning what the heads need.

    No model edit required: only model.E / model.blocks / model.nout / model.unembed
    are touched, so this works on any checkpoint in the lineage.

    Returns (logits [B,T,V], final [B,T,d], {i: h_i [B,T,d] for i in read_blocks})
    where h_i is the OUTPUT of model.blocks[i] ("attach at block i") and `final`
    is the normalised top hidden -- the same tensor unembed sees.
    """
    x = model.E(ids)
    want = set(read_blocks)
    hmap = {}
    for i, b in enumerate(model.blocks):
        x = b(x)
        if i in want:
            hmap[i] = x
    final = model.nout(x)
    return model.unembed(final), final, hmap


def read_at(h, pos):
    """Gather one read position per row: h [B,T,d], pos [B] -> [B,d]."""
    return h[torch.arange(h.shape[0], device=h.device), pos]
