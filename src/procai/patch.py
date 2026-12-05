"""Entropy patching (BLT-lite phase 1): variable-length byte patches.

Idea (after Meta BLT 2024): group predictable bytes together, split where
surprised. A patch covers many bytes per step (vs BPE ~3.8 chars/tok),
so the model needs fewer steps per text. This module is the DATA side:
entropy model + deterministic patcher + density metrics. Architecture
integration (patch encoder instead of embedding lookup) is phase 2.

Entropy model: byte n-gram (order N) with add-k smoothing over observed
contexts only (sparse dict, no 256^N table). CPU-friendly, deterministic.

Status: parked research, no callers yet (see docs/ARCHITECTURE.md code map).
"""
import math
from collections import defaultdict


class NGramEntropy:
    """P(next byte | previous N-1 bytes), trained on raw bytes."""

    def __init__(self, order=6, k=0.1):
        self.order = order
        self.k = k
        self.counts = defaultdict(lambda: defaultdict(int))
        self.totals = defaultdict(int)

    def train(self, data: bytes):
        n = self.order
        for i in range(len(data)):
            # all suffixes (backoff chain must be populated, not just longest)
            for L in range(1, min(i, n - 1) + 1):
                ctx = data[i - L:i]
                nxt = data[i]
                self.counts[bytes(ctx)][nxt] += 1
                self.totals[bytes(ctx)] += 1
            self.counts[b""][data[i]] += 1
            self.totals[b""] += 1

    def entropy(self, ctx: bytes, nxt: int) -> float:
        """Surprisal of nxt after ctx (bits). Backs off to shorter ctx."""
        for L in range(min(len(ctx), self.order - 1), -1, -1):
            c = ctx[len(ctx) - L:] if L else b""
            tot = self.totals.get(c, 0)
            if tot > 0:
                p = (self.counts[c].get(nxt, 0) + self.k) / (tot + 256 * self.k)
                return -math.log2(p)
        return 8.0

    def patch(self, data: bytes, threshold=4.5, max_len=16):
        """Split bytes into patches: cut BEFORE a byte whose surprisal
        exceeds threshold (or at max_len). Deterministic."""
        patches, cur = [], bytearray()
        for i, b in enumerate(data):
            ctx = data[max(0, i - self.order + 1):i]
            s = self.entropy(ctx, b)
            if (s > threshold or len(cur) >= max_len) and cur:
                patches.append(bytes(cur))
                cur = bytearray()
            cur.append(b)
        if cur:
            patches.append(bytes(cur))
        return patches


def density_report(patcher, texts):
    """texts: list of BYTES. Returns (bytes/patch micro-average, total patches).
    Compare against BPE chars/token on the same text (UTF-8: 1 char ~ 1 byte
    for ASCII-heavy corpora; CJK/code symbols differ - note it)."""
    tot_b, tot_p = 0, 0
    for t in texts:
        ps = patcher.patch(t)
        tot_b += len(t)
        tot_p += len(ps)
    return tot_b / max(1, tot_p), tot_p
