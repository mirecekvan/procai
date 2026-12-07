# S3c - Co-Finetuned Content-Addressed Slot with Supervised Sparse Writes

Status: post-launch follow-up to S3 (KILLED 2026-12-07). Prototype:
`DeltaSlotC` in `src/procai/torch_model.py` (additive; `DeltaSlot` untouched) +
`scripts/s3c_tiny.py` (task code imported from `scripts/s3_tiny.py`).
CPU smoke: PASSED end-to-end, verdict INVALID at smoke scale (expected).

## 1. The failure S3 actually measured

S3-tiny: 8 pairs planted at 0.5/1/2/4x a SWA-64 window, 1-pass base, then
mem-only finetune (frozen backbone + fresh slot, plain BCE 1/0.02) vs a
full-model no-mem control. KILL, decisive: beyond gain -0.175, gain>0 on 0/8
seeds, in-window drop >3pp on 3 seeds. Gate was NOT collapsed
(aux-AUC 0.66-0.99). The logged mechanism: g_neg 0.03-0.12 x ~300 filler tokens
per sequence vs 8 facts -> filler write mass 1.1-6.3x the fact write mass; the
single delta matrix becomes a filler average and the 8 bindings are erased.
Two confounds were logged with it: (a) mem-only on a frozen mid-training
backbone vs a full-model control; (b) no write-threshold curriculum.

One number matters for the follow-up: with gates zeroed, the SAME mem-arm
weights scored lower than with the slot on in 6/8 seeds (+0.00 to +0.115
beyond). The slot was a net positive against its own ablation; it lost to the
control because the arm's backbone was handicapped, not because memory did
nothing.

## 2. What changes vs killed S3 (only four things)

Store, capacity (v=32 tiny / v=64 full), task, base training, eval and the
+10pp bar are UNCHANGED.

| axis | S3 (killed) | S3c |
|---|---|---|
| training regime | mem-only, backbone frozen | co-finetune backbone+slot; control finetunes all params with identical steps/data/lr |
| write loss | plain BCE to 1/0.02 | pos-weighted BCE (pos_weight=5) + ramped L1 on negative writes + gate temperature 1 -> 0.25 |
| read | every token, unscaled r = S q | read gate rg supervised (1 on key/answer tokens): out = h + Wo(r * rg) |
| addressing | q RMS-normalized, k raw | k RMS-normalized like q (symmetric cosine-like keys), learned address bias on Wk/Wq |

Why each is the minimal fix:
1. Co-finetune removes the frozen-backbone confound; the comparison is now
   mechanism-vs-control with the same trunk capacity.
2. The write loss directly optimizes the measured failure. Plain BCE over
   97.5% negatives has the trivial optimum "g ~= 0 everywhere"; positives get
   pos_weight, negatives get an explicit L1 mass penalty, and tau annealing
   lets the gate become near-binary so "a little write everywhere" is no
   longer a low-loss solution.
3. The read gate stops the slot from injecting a filler-averaged read into
   every residual position. Read labels are free from the generator (answer
   positions); no task-code fork.
4. Normalizing k makes write and read use the same geometry: retrieval is an
   inner-product (content) match, independent of key magnitude.

## 3. Exact objective

L = CE(answer-only) + lam_aux * (BCE_w + 0.2 * BCE_r) + lam_sp(t) * mean(g * (1-fact))

- BCE_w = class-balanced BCE on write-gate probabilities, pos_weight=5,
  target 1 on fact tokens / 0 elsewhere (the existing gen_sequence fact mask).
- BCE_r = BCE on read gates, target 1 at answer-1 (query key: the read that
  predicts the answer) and answer positions, 0 elsewhere.
- lam_sp(t) ramps 0 -> 2.0 over the first 30% of finetune steps.
- tau(t) = 1 - 0.75 * min(1, t / (0.5 T)) for both gates.
- Init is S3's: wg bias -2 (g~0.12), Wo zero, so the slot is invisible at init.

## 4. Read path (content, not recency)

Per token: k = RMS(Wk h), q = RMS(Wq h), u = Wv h, g = sig(Wg h / tau),
rg = sig(Wr h / tau_r), r = S q, S <- S + g (u - S k) k^T/(||k||^2 + eps),
out = h + Wo(r * rg). There is no position embedding or recency term in the
address; S q is an inner-product lookup of stored (key -> value) bindings, and
the read gate decides WHEN a lookup is issued. Recency dominance in S3 came
from unbounded writes, which the write curriculum fixes; multi-slot content
routing is a separate axis that cannot stop erasure (all slots would still take
filler writes) and is deferred to a v2 ablation only if S3c passes.

## 5. Pre-registered rules (repo style, 8 seeds)

- INVALID floor: mean control in-window < 0.50 -> INVALID (task not learned;
  rerun longer; never read as KILL).
- KILL (i) beyond-window gain (S3c - control) < +10pp;
- KILL (ii) gate unhealthy: mean write AUC < 0.80 or mean read AUC < 0.70 or
  mean g_neg > 0.10 after the curriculum;
- KILL (iii) write SNR < 1.0, where SNR = g_pos*n_fact / (g_neg*n_filler):
  filler write mass >= fact write mass is the exact S3 failure mechanism;
- KILL (iv) in-window drop (control - S3c) > 3pp;
- KILL (v) gain > 0 on < 6/8 seeds (KH-1: no hero seeds).
Reported, not killed on: gates-zeroed ablation off_by (memory net-negative if
off_by > mem_by).

## 6. Prototype + smoke evidence

- `--parity` (mechanism sanity, all pass): at init forward_mem == forward
  bit-equal (Wo=0); after one full-strength delta write the store returns the
  written value for the written key (max err 1.2e-7); write/read gate shapes.
- CPU smoke (30+30 steps, 2 seeds, batch 8, 38s):
  `scripts/s3c_tiny.py --device cpu --steps 30 --ft_steps 30 --seeds 2 ...`
  -> INVALID (control in-window 0.031), i.e. the harness runs end to end but
  30 steps cannot learn the task - the floor fires exactly as designed.
  Gate health at smoke scale is already in the target regime: write AUC 1.00,
  read AUC 0.96, g_pos 0.94-0.95, g_neg 0.009-0.018, SNR 4.3-8.3
  (S3 at 2000 ft steps: g_neg 0.03-0.12, SNR ~1-6).
  Logs: `logs/s3c_smoke.log`, `logs/s3c_smoke.json`.

## 7. Assessment: worth GPU time?

WEAK YES - worth exactly ONE 8-seed GPU run (~4h on the 3070Ti) post-launch,
then close the line either way. Reason: in S3 the slot beat its own gates-off
ablation on 6/8 seeds and the gate already separated facts from filler, so the
KILL was largely a training-regime confound; the one measured failure (filler
write mass) is exactly what the new curriculum optimizes. If the run misses
+10pp, filler swamping in soft-write single-matrix slots is the fundamental
answer at this scale, not a tuning problem.
