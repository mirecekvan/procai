# ProcAI v4 arch sketches (post-launch lineage, fresh pretrain)
Rank by expected value: S1 Place-Value Gating > S3 Write-Gated Delta Slot > S2 Modular Audit.
Hard constraints honored: no 4th vertical loop, no PHOTON-clone, 8GB GPU, tiny-validation each.

## Survey: Dec-2026 SOTA that actually replicated at small scale
1. Horizontal recurrence works as SPECIALIST solver: 7M TRM 87% Sudoku-Extreme, 45% ARC-1
   (Less-is-More, Oct-2025); unified 13.6M recipe hits 72% arith-OOD (vs 36%) via intermediate
   grad-horizon (2,2) + big batches; explicit hierarchy unnecessary (arXiv:2609.39967, Sep-2026).
2. Parallel-attempts + SELECTION works: PTRM (same 7M TRM, K=100 noisy rollouts, Q-head pick)
   Sudoku 87->99%, PPBench 63->91% (arXiv:2605.19943, May-2026). Selection, not voting, is key.
3. Hybrid recurrence+attn is industry consensus: Olmicro 275M-2.7B = 80% Gated DeltaNet + 20%
   full attn with NO positional encoding at all (Ai2, Nov-30-2026). Validates our hybrid direction.
4. Delta-rule memory reaches 1M tokens on OUR GPU class: KH-1 (16M adapters on frozen 350M,
   0.84GB, 32k tok/s on 8GB 3070Ti, 1M-recall 0.90 fresh-stream) (01TEK/Zenodo 2026). Caveat:
   seed variance 0.90/0.68/0.58 over 3 seeds; dense-name text competes for fixed slots.
5. Significance-aligned positions give 6x length-gen on addition (Abacus, McLeish May-2024;
   Position Coupling, Cho NeurIPS-2024); random-float PE also helps (arXiv:2602.14050, Feb-2026).
   All shown for ATTENTION; transfer to gated recurrences is untested = our opening.
6. Small-model verification needs ASYMMETRY: ICLR-2026 T1 (1B + code-interpreter filter beats 8B
   on MATH; learned-only verifiers fail memorized computation); majority-vote SC HURTS small
   models on most hard items, oracle-gate gets 109-174% of always-SC at ~1/4 compute (Aug/Nov-2026).
7. Honest nulls: sparse vector memory on frozen Qwen-0.5B stores 100 bindings (1.00 seen) but
   generalizes zero (0.00 unseen) (Zenodo, May-2026); Flare-1M control shows no win vs param-matched
   GPT at 1M (NorthML, Oct-2026). Small-scale memory needs the right TRAINING, not just the layer.
8. Framing (rho:geon Dec-2026, engaged honestly): vertical looping = efficiency at best (matches our
   3 NULLs: #17 gate decayed to 0.09, #19 deltas -0.001/+0.023); horizontal = endgame but unintegrated
   with LM pretraining (all TRM wins are puzzle-specialists). So: no 4th vertical loop, no full
   horizontal bet; S1/S3 take the trainable middle (invariance + supervised associative write).

## S1. Place-Value Gating (PVG): length generalization [RANK 1]
Attacks (2): 4-digit addition 1/40; products >12x12 at 25%.
Mechanism: PGLR gates get a significance-conditioned bias. Significance s_t in {0..15,EMPTY}:
R2L digit index (units=0) from (a) explicit col markers in work-mode traces (causal, already in
context), or (b) direct mode via a length-predictor head L^ (answer digit-count), s=L^-1-j.
f_t=sig(W_f h_t + U_f e[s_t]), i_t=sig(W_i h_t + U_i e[s_t]); e=16x32 table shared over 14 PGLR
blocks, U per-block dx32; s=EMPTY gives zero bias (safe fallback). RoPE untouched.
Why-it-wins: absolute positions make "column 4" a never-seen program; significance makes every
column the SAME program, so the learned 1-3-digit procedure transfers to 4-6 digits. Data cannot
buy this: #21 proved in-range learnable (+35pp tadd2) with EXACTLY zero transfer (tadd4 ~0) --
traces buy observability, PVG buys invariance. Composes with proven #21 column dialect.
Budget at 93M: e (512) + U_f,U_i 14x2x640x32 (573k, 0.6%) + length head (10k). Compute +0.2%.
Tiny protocol (loop_tiny.py pattern, d=128 ~1M, SWA-64, <4h): train add/sub <=3 digits (+ column
traces w/ col markers); test 4-6-digit direct + column; control = identical run s_t=EMPTY; 8 seeds.
KILL if: (i) 4-6-digit exact gain < +15pp over control; (ii) <=3-digit drops > 3pp; (iii) shuffled-s
ablation keeps >50% of gain (gain must COME from significance); (iv) L^ accuracy <90% on 4-6-digit
(direct-mode enabler; work-mode exempt). All pre-registered, one command, JSON log like #19.
Top risk: L2R emission cannot observe significance without lookahead -- if L^ misfires, ALL columns
mislabeled and direct mode goes BELOW baseline; work-mode path bets col markers survive pretraining.

Loop-for-depth companion arm (same control decides depth-vs-invariance; external review
contributed two load-bearing design rules, recorded here so v4 builds them right):
(R1) VERTICAL/HORIZONTAL SEPARATION: the inner loop iterates ONLY over h_t while reading a
FROZEN S_{t-1}; the horizontal S_{t-1}->S_t transition fires exactly ONCE per token. Rationale:
per-iteration S writes let heavy tokens erase old context faster than light ones (rate-coupled
forgetting). VIOLATION = instant redesign, not a tuning knob.
(R2) INPUT INJECTION: re-add h_t^{(0)} every iteration. Without it the shared-weight loop
collapses to a point or drifts off-distribution within a few iters (fixed-point/atractor failure).
(R3) COMPUTE DIRECTION: L2R-without-scratch forces full carry propagation BEFORE the first output
digit (4-digit chains span the input); the loop must do it all pre-first-token. That is WHY S1 is
scoped work-mode-first: col markers + emitted columns ARE the scratch that offloads direction;
the loop arm answers "can latent iteration substitute for emitted scratch?" if NO (predicted by
our 3 NULLs + gate-decay), depth is dead and invariance (PVG) is the only remaining lever.
Decision record: loop-vs-stash is TESTED, not debated -- both arms share the S1-tiny control.

Position coupling (data/attic/poscoupling.md, 2026-12-07): COMPETE FIRST, stack
only if both pass. Coupling rewrites attention addressing (2/16 blocks, strong
external evidence: 6x transfer at 4-63M); PVG rewrites recurrence gating (14/16
blocks, zero external evidence). Same s_t, same work-mode scope, 4 arms x 8
seeds. Order: fix measurement (12k probe) -> A1 additive (zero-init, recall-safe
by construction) -> B1 forget-reset -> A2 (true coupling) gated on recall floor
-> A1+B1 vs shared base. RFS excluded (context OOD, not digit transfer). Note:
NeurIPS-2024 paper is arXiv:2405.20671 (not 2410.15787, the ICLR-2025 follow-up).

## Amendments from external review (2026-12-06, all accepted)

S1: (a) DIRECTION: work-mode already emits columns ones-first (R2L: `7+6+0=13
2+5+1=8...`, proven learnable in #21), so s_t needs NO marker tokens and NO
lookahead: s_t = count of equations emitted so far (causal counter, free).
Col markers are the BACKUP if the counter proves brittle in pretraining.
Direct L2R keeps L^, but trained with tolerance and scored split (length-error
vs compute-error) so a `99999+1` off-by-one cannot kill working PVG.
(b) OPERAND ORDER: same-column same-s_t is the wanted alignment signal, but
PGLR must split operands on the operator -- tiny protocol LEADS with
subtraction (non-commutative: `274-358` exposes superposition instantly),
addition second. (c) First tiny to run: S1 (sharpest failure 1/40 + #21
composition + loop-arm control included).
S3: (a) CAPACITY: tiny keeps facts/v ratio equal to planned v=64 (v=32 with
full distractor load would fail on dimension, not architecture). (b) STABILITY:
RMSNorm on q_t (mirror the k_t denominator) + log q/k cosine drift 100-vs-2000
(a PGLR-background rotation kills S q contrast silently). (c) REAL CORPUS: aux
BCE (1/0.02) ONLY on synthetic spans with free labels; on unlabelled web/code
MASK the BCE and keep a weak L1 write penalty, else the gate unlearns storing
real definitions. Two-phase: supervised-synthetic -> L1-real.
S2: EARLY HEADS as primary: attach m^/n^ at block 8/10 output (problem encoded,
digits not yet emitted) so residue errors are independent of digit errors BY
CONSTRUCTION TIMING; final-layer heads become the ablation. Kill rule (iv)
(independence measurement) decides between them.

## S2. Modular Audit (residue-checksum head): honesty/verification [RANK 3]
Attacks (2): CHECK-matches imitation (shape without verification); product/division digit slips.
Mechanism: two aux heads on final hidden state at answer tokens: m^=softmax(W_m h) over mod-9,
n^=softmax(W_n h) over mod-11 residues, joint CE (lambda=0.1). Inference: k=8 batched candidates
(generate_batched already does 12k tok/s); HOST code (exact, not learned) digit-sums each
candidate and keeps those with sum==argmax m^ AND mod-11 match; survivors ranked by likelihood;
no survivors -> greedy fallback. Asymmetry (ICLR-T1 lesson): the judge's hard part is offloaded
to 3 lines of exact Python -- the CHECK is EXECUTED, never imitated. Mod-9 catches ~89% of
single-digit slips; mod-11 catches transpositions (our `9x7->71` failure class).
Why-it-wins: P(residue|question) is EASIER (single digit, periodic, low entropy) than P(answer|
question), and consistency-between-heads is a NEW signal no SFT loss provides. Data teaches answers;
only a test-time rejection mechanism buys "refuse your own wrong digits". No vote (SC-backfire safe).
Budget at 93M: (9+11)x640 = 13k params (0.01%). Compute: k=8 batched gen + free host arithmetic.
Tiny protocol (d=128 ~1M, <4h): train 2-3-digit x/div direct + residue heads; test held-out products
+ corrupted-candidate (1-digit-perturb) discrimination; 8 seeds vs greedy-only control.
KILL if: (i) mod-9 head <85% held-out; (ii) filtered best-of-8 < greedy +5pp; (iii) false-reject
>15% (kills yield -- RFT 3.5% lesson: filters can't create correctness); (iv) correlated errors:
P(head wrong|digits wrong) must be ~= P(head wrong) -- if >2x independence, both heads share one
wrong belief and the audit is theater. Independence is MEASURED, not assumed.
Top risk: correlated errors -- trunk derives wrong digits AND consistent-with-wrong residue from the
same hidden state (CHECK-imitation one level up); plus yield cap (only helps the 25-70% band).

## S3. Write-Gated Delta Slot (WGDS): recall reach past 512 [RANK 2]
Attacks (1): 512-window recall cliff (1000+ tokens 0/10; data fixed floor, not reach).
Mechanism: ONE delta-rule associative matrix S in R^{vxv} (v=64) after block 11 (deeper SWA reads
exact local evidence, slot writes what it found). Per token: k=W_k h, q=W_q h, u=W_v h (d->v);
read r=Sq, up-project; write S <- S + g_t (u_t - S k_t) k_t^T/(||k||^2+eps); out=h+W_o r, W_o
zero-init (invisible-at-init, Flare trick). Write gate g_t=sig(w_g.h+b) with AUX supervision: BCE
toward 1 on needle/fact tokens (positions are FREE labels from our gen_recall_gap generator, reused
as pretrain aux loss), toward 0.02 elsewhere (sparse-write prior against thrash). Read every token,
content-addressed, distance-invariant: SWA<=512 exact, PGLR gist, S ~= 64 retrievable bindings.
Why-it-wins: #20's exact-zero beyond-window delta (floor 0->10/10, 1000+ still 0/10) is the cleanest
"data cannot" evidence we own -- the window edge is where gradient-carried info dies, and only a
distance-invariant store crosses it. KH-1 de-risks the GPU class (0.84GB/1M on 3070Ti); Olmicro
de-risks DeltaNet-native pretraining. RAG-complementary, not competing.
Budget at 93M: W_k,W_q,W_v,W_o ~= 164k (0.2%); state 4k numbers (16KB) vs 320MiB for a 32k window.
Tiny protocol (d=128, v=32, SWA-64, <4h, #19 pilot-faithful: train base, then WGDS-finetune vs
no-memory control, identical steps -- from-scratch confounds trainability): needles at 0.5/1/2/4x
window; 8 seeds. KILL if: (i) beyond-window (2-4x) gain < +10pp; (ii) gate collapse (mean g outside
[0.05,0.95] or aux-AUC <0.7); (iii) in-window drop >3pp; (iv) gain >0 on <6/8 seeds (KH-1 lesson:
no hero seeds). v=64/128 ablation only if v=32 passes.
Top risk: seed variance + capacity thrash (KH-1: 0.90 vs 0.58-0.68; dense-name prose competes for
fixed slots) -- if the gate learns "write everything", S blurs into an average (delta erasure);
aux write-supervision is unproven as the fix.

## Validation log (tiny harnesses)

- S1-PVG: KILL at recurrence site (TF-OOD 0.605 vs 0.633); A1-coupling: KILL
  (TF-OOD 0.620 vs 0.607). Both INVALID on exact (floor), both dead-even on
  teacher-forced OOD digits. Length-via-position parked.
- ARCH REVIEW (2026-12-07, all confirmed by reading, all fixed): (1) B1 variable
  shadowing ran generation on a mutilated net (first B1 run VOID, rerun);
  (2) exact scorers demanded answer-then-silence (continuation failed exact ->
  leading-run semantics in pv/a1/b1 harnesses); (3) L^ trained on padded-input
  tail, evaled on prompt-end (-> lpos prompt-end reads). S1/A1 verdicts STAND:
  they rested on teacher-forced parity, unaffected by all three.
- B1-tiny P0-fixed run DIED to a server restart before printing seed 1
  (2026-12-07, no harness checkpointing); GPU goes to the v3.2 chain
  instead (launch tomorrow). Rerun post-launch with --save_every-style
  seed logging if the tiny-harness protocol grows it.
- B1-tiny STOPPED FOR FUTILITY at 3/8 seeds (2026-12-07, stopped early,
  NOT a verdict): in-col pooled mean 0.158 (needs >= 0.50; remaining seeds would
  need to average 0.705 vs 0.158 observed), exact-OOD 0.000 on all 6 arms
  (kill bar needs +0.15 gain), TF at parity-or-worse (0.59-0.63 vs
  0.61-0.65). Completing the run could only return INVALID (floor) or
  KILL-on-exact-gain; a PASS is ruled out. The d=128/12k-step exact-trace
  task does not support exact-OOD claims (same floor that left S1/A1 to
  TF reads). R1 keeps its TF-gain read; S3c (needle task, no trace
  floor) unaffected.
- S3c-tiny PASS (2026-12-08, 8/8 seeds, d=128, 3000+2x2000 steps, v=32,
  hoisted DeltaSlotC): beyond gain +0.318 (bars: >= +0.10; per-seed
  +0.097/+0.421/+0.094/+0.738/+0.115/+0.196/+0.584/+0.297, positive 8/8,
  needs 6/8); gates healthy (write AUC 1.00, read AUC 1.00, g_neg <=
  0.002, needs <= 0.10); write SNR min 34 (needs >= 1.0); in-window
  drop ~0.000 (needs <= 3pp); control in-window 0.996 (INVALID floor
  0.50 cleared). The S3 failure (filler swamping at g_neg 0.03-0.12)
  is gone under co-training + write/read supervision. Caveats: gain
  variance is wide (+9 to +74pp) and control beyond-window swings
  0.26-0.74 by seed; tiny needle scale only. V4 pillar-1 (GatedDelta
  core) keeps its green light; V4_REVIEW gates (chunk-vs-step
  agreement, 2k-step stability, tiny needle duel) still block
  pretraining. Run: 9772s total (~1230s/seed) on locked clocks.
