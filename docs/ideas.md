# ProcAI - research idea lab

Rules: every idea must name the weakness it attacks plus a metric
reachable in ~2 weeks on CPU. Otherwise it is poetry, not invention.

## Where the lab stands (2026-09-28)

Base model: **v3, 93.0M params, VAL 2.111 (ppl 8.3), 18/53 on the verifiable
benchmark**, trained 120k steps over 1.97B tokens (~1 epoch) of a 2.03B-token frozen
corpus. Full numbers in `docs/STATUS.md`; per-run eval in `logs/eval_history.jsonl`.

Update 2026-11-02: the v3.1 continuation (answer-only loss, digit-split numbers) moved the
53-task score to 36/53; see `docs/REASONING_PLAN.md`. The bets below were written against
the v3 base.

Three things are true at once and they define the next move:

1. **Pretraining is healthy and running out of easy wins.** 1.97B tokens took
   VAL from 3.93 to 2.11 and the curve was still descending at step 120000.
   Every "make each step teach more" idea (MTP, surprise filter, exotic
   optimizers beyond Muon) has now failed a pilot. The corpus is the lever
   that is still unspent: `data/reasoning_bpe_v3_12000` (731M train / 15M val
   tokens, built 2026-09-21) is **tokenized, frozen and never trained on**.
   (Update 2026-11-02: the #11 pilot below spent this exact lever and it was
   a domain shift, not a gain. The corpus lever that *did* work was different:
   synthetic answer-only tasks plus replay - see #16.)
2. **Arithmetic and multi-step reasoning are the hole**, not knowledge:
   seq 7/10 and fact 6/14 vs arith 1/8 and arith2 0/6. The model can recall
   and complete patterns, it cannot compute. (Update 2026-11-02: v3.1 shrank
   this hole without closing it - held-out 2-3 digit add/subtract are 68-88 %,
   but products past 12x12 and 4-digit addition still fail. See #16.)
3. **Post-training is starved by its own data.** RFT pass@4 on GSM8K is 3.5%
   (14 correct traces from 400 problems x 4 samples). RFT round 1 cost ~55 min
   of GPU and scored 17/53, one *below* the base. The loop is fine; the yield
   is not. Until pass@k is high enough to matter, RFT is not the lever.
   (Still true after v3.1 - RFT was never run on it.)

## Active candidates

1. **Fast weights / test-time training** - the model learns WHILE answering
   (rewrites a small memory from context). Weakness: frozen weights at
   inference. Metric: recall + reasoning score. Status: queued.
2. **Honest training (anti-hallucination)** - abstention head ("know / do not
   know"), loss penalizes confident errors more than admitted uncertainty.
   Weakness: cross-entropy rewards fluent confabulation. Metric: ratio of
   confident errors vs. abstentions on the 53-task benchmark. Status: queued.
3. **Graph hippocampus** - Czech knowledge/relation graph as fast exact memory
   next to the PGLR cortex. Weakness: facts in parameters are expensive and
   hallucinate. Metric: fact score + query latency. Status: proposal
   (cs corpus not yet collected).
4. **Sleep loop** - wake (collect episodes) then sleep (replay + distill + prune).
   Weakness: training and use are separate phases. Metric: model size down,
   score steady. Status: proposal.
5. **Infinite reasoning** - loop of generate, verify, backtrack until the
   verifier is confident. Weakness: one pass = shallow thinking. Metric:
   reasoning score vs. thinking steps. Status: proposal.
6. **Sparsity / MoE** - only ~2% of parameters active per token (brain: 20 W).
   Weakness: everything fires on everything. Metric: tok/s on CPU at equal
   score. Status: proposal.
7. **Beyond the neuron** - the classic neuron (weighted sum + one nonlinearity)
   is a cartoon of a real cell. Candidates: (a) fast weights - synapses that
   change while thinking (links to 1); (b) dendritic units - two-stage
   nonlinearity per unit (cheap, solo-testable); (c) KAN edge functions -
   learnable activations on edges instead of fixed ones on nodes.
   Weakness: the unit is dumb, all the work is in the wiring. Metric: VAL +
   reasoning at equal parameter count. Status: proposal.
8. **Extremely fast training (no distillation, no shortcuts)** - every step
   must teach MORE: (a) multi-token prediction - PARKED (two pilots negative:
   tied -0.36, split -0.15 VAL; interference confirmed, code kept behind flag);
   (b) surprise filter - backprop only on the hardest sequences per batch -
   PILOTED 2026-09-18, NEGATIVE (VAL 5.98 vs 5.67 baseline: selecting the hard
   half drops the easy signal faster than it sharpens the hard one), PARKED;
   (c) optimizers: Muon VALIDATED (VAL 5.669 vs AdamW 5.894 @2000 steps, 1.17x
   wall time -> wins VAL/hour; ns_steps default 3); Lion + SophiaH-lite and
   MuonClip + ShampooLite all pilot-negative - PARKED; ScheduleFree pilot was
   the best of the lot (VAL 5.61) and is the only one still worth a full run,
   but it is untested at seqlen 1024 where its no-schedule nature may fight
   the WSD ramp; (d) fast weights - links to 1.
   Weakness: every step teaches too little. Metric: VAL/hour. Profile done:
   matmuls at hardware ceiling, OOM (not tok/s) is the binding constraint.
   Verdict so far: the per-step-densification well is dry at 93M. Stop
   optimizing the step, start changing the data (#11). (Update 2026-11-02:
   #11 piloted negative. The data change that worked instead was synthetic
   answer-only tasks - see #16.)
9. **A completely new training loop (instead of backprop)** - backprop eats
   memory (stores all activations); forward-only methods use O(1) memory,
   which means 10x bigger batches on the same laptop. Candidates:
   Forward-Forward (two forward passes, local goodness, no backward),
   synthetic gradients (layers learn in parallel), curiosity tasks from within.
   Weakness: backprop is a memory hog and a monopoly. Metric: VAL/hour on
   15 GB RAM vs. backprop. Status: proposal.
10. **Verifiable post-training (RFT) - the yield problem, not the loop** -
   generate k traces per checkable problem, keep only checker-verified ones,
   train on those. Loop works (rft.py), data does not: GSM8K pass@4 = 3.5%
   (14/400), RFT round 1 -> 17/53, one below the 18/53 base. Weakness: the
   base model cannot produce a correct chain, so the filter throws away
   everything the model does not already know. Metrics: pass@k on GSM8K
   (k=4 -> 16) before any fine-tune counts; 53-task score after. Status:
   instrumented, starved. Cheap next probe: raise k to 16 with temp 1.0 on
   only 200 problems and see if the yield curve is flat (capability limit) or
   rising (sampling limit) - that decides between "more k" and "better data".
   NOTE 2026-09-28: generation is no longer the bottleneck - rft.py batches k
   streams per step now (exact, ~4x on the 3070: ~54 min -> ~13 min for
   400x4x150), so a "raise k to 16" probe is cheap on wall clock. The open
   question is still the 3.5% yield. (Still open - v3.1 never ran RFT.)

    **RESULT 2026-12-06 (RIFT pilot, Liu et al. 2601.09253 Eq.5, verified against
    the paper):** first attempt (direct-mode self-samples as D-, teacher LEDGER
    as D+) was TWO confounds at once - 0/1600 yield (the #### checker mismatches
    v3.1's direct format) and a format mismatch that would teach shape preference
    (file deleted, `rft.py --ledger/--prompts_in` added instead). Correct design:
    D+ = 208 v3-teacher LEDGER traces + D- = 801 self LEDGER attempts (v3 arm,
    k=8, same 104 prompts, ~4% self-yield) + 31 self-pos, 2 epochs from the v3
    arm, lr 5e-6. Delta: 53 35->36, FIRST 33->34, arith 262->252 (gave back the
    SFT +10 or noise - indistinguishable without a second seed), LEDGER 5->9
    (synth only, GSM8K still 0), digit-free +0.004. Verdict: NULL as a stage -
    no clear gain for the complexity + GPU at ~4% self-yield (the paper's gains
    came at 66-85% pos rates with mixed problems). Not promoted; RIFT stays in
    the toolbox for LATER (higher k, v4 D+, more epochs). See #18 for the pilot
    it staged on.

    **CORRECTION 2026-12-06 (pre-launch audit P0):** the NULL above is
    CONFOUNDED, not clean: train_rift's minority fallback repeated ONE positive
    ~140x/epoch at 239/801 (measured 23x at 10/100). Treatment delivery was
    broken, so ~zero effect proves nothing. Fix committed (modulo cycling +
    FIRST-#### labeling + numeric-only D+ + seeds); verdict downgraded to
    INVALID, honest re-run queued on the same 1040 samples when GPU frees.

    **RE-RUN 2026-12-06 (clean: modulo cycling, FIRST-#### labeling, 266/774):**
    53 35->36, FIRST 33->34, arith 262->254 (gave back the SFT +10 again -
    twice now, so likely real: RIFT un-does fragile SFT arith while adding
    nothing), LEDGER 5->7 (noise), digit-free -0.009. Verdict: NULL, clean
    this time. Parked: the paper's gains need high pos-rates we don't have
    at ~4% self-yield; RIFT needs its own study (higher k, v4 D+, epochs),
    not a Tuesday slot.
11. **The corpus is the unspent lever (PILOTED 2026-11-02, NEGATIVE)** - the reasoning mix
   `data/reasoning_bpe_v3_12000` (731M train / 15.0M val tokens over 1.59M
   docs, frozen split 2026-09-21, of which 7,459 are GSM8K solutions) is
   tokenized, committed and never trained on. Weakness: the v3 curve is still
   descending at 120k steps, so more *good* tokens beat more clever steps -
   and every step-densification idea is already parked. Metric: VAL on the
   v3full frozen split after N tokens of reasoning-mix training, judged
   against the v3 curve at the same token count. Status: piloted 2026-11-02, negative -
   verdict below. Care: reasoning VAL is a different split, never mix the
   two numbers.

   **RESULT 2026-11-02 (pilot, 2000 steps from v3 step 120000, half LR, no final anneal, control
   on the original corpus with identical settings):**

   | | VAL original corpus | VAL reasoning split | 53 tasks |
   |---|---|---|---|
   | v3 (step 120000, annealed) | 2.111 | 2.247 | 18/53 |
   | + reasoning mix | 2.301 | **1.945** | 15/53 |
   | + original corpus (control) | 2.136 | 2.268 | 18/53 |

   Verdict: **a domain shift, not a general gain.** The reasoning mix lowers loss on its own
   distribution by 0.30 (vs. control) and pays 0.165 on the original one (the control itself
   drifts +0.025 from re-warming an annealed model); the 53 tasks go down, not up (fact 6 -> 3).
   More reasoning tokens do not make this model reason; they make it better at reasoning-shaped
   text. Neither run was annealed at the end, so the gap would shrink somewhat, but not change sign
   on the original corpus. Do not run it as a full continuation. See `docs/REASONING_PLAN.md` for
   the plan that targets the actual failure (format + digit-aligned arithmetic).

## Shelved / dead

- (nothing yet - dead ideas get deleted, not fertilized)
- parked-with-numbers (kept in place above so the verdict is not re-litigated):
  MTP heads (#8a), surprise filter (#8b), Lion / SophiaH-lite / MuonClip /
  ShampooLite (#8c), RFT round 1 (#10), vocab > 12k (#12).

## Rules of the game

1. One bet at a time. 2. Smallest measurable experiment first. 3. A week
   without numbers means stop.

## 12. Tokenizer density (new lineage only)
Bigger BPE measured: 12k (2.87/3.79) -> 24k (3.06/3.92) -> 32k (3.15/3.97
ch/tok code/prose). Diminishing: +10% density for +13M embedding params.
Verdict: 12k stays; vocab scaling exhausted. Real density needs patching
research (BLT-style entropy patches, MegaByte hierarchy) - new lineage,
parallel track, never touches a running run.

## 13. Parametric facts (the grammar-vs-facts split)

Grammar is learned in 1k steps (statistics); facts need frequency (a fact
seen 3x in 2B tokens gets ~zero gradient). Small models are always fact-poor
vs big ones - physics, not a bug. Three levers, no arch magic required:
(a) high-value repetition: duplicate knowledge-dense docs (textbooks) instead
of pure dedup - frequency IS memory; (b) hippocampus/RAG: don't memorize,
look up (ideas #3) - the architecturally honest answer; (c) entity-centric
objectives (SpanBERT/ERNIE-style salient-span masking) as v4 research bet.
Product goal is NOT "knows everything" (impossible at 93M) but "knows the
core + retrieves the rest + reasons over it".

## 14. Long context - infrastructure done, capability MEASURED not (2026-09-28)

The 8192-token RoPE ceiling and the token-by-token prompt feeding are both
fixed (`docs/BENCHMARKS.md`, "Long context"; harness `scripts/longctx_check.py`), so a
1M-token prompt is a 47-second job instead of a 5-hour one. Generations are
byte-identical to the old path and VAL/53-task are unchanged - pure plumbing,
deliberately capability-neutral.

**Measured, not guessed** (`longctx_check.py` section 6: one secret code hidden
in text, greedy, 10 codes per point, context 8192, filler frozen in the script
so the numbers are reproducible):

| needle this far back | exact recall |
|---|---|
| 0 tok | 0/10 |
| 250 tok | **10/10** |
| 500 tok | 0/10 |
| 1000 / 2000 / 4000 tok | 0/10 |
| floor: 64-token context, no filler at all | 6/10 |
| middle of 1k / 4k / 16k / 65k / 131k / 262k | 0/3 at every length |

Two conclusions, both uncomfortable. (1) The recall cliff sits exactly at the
512 window edge: perfect at 250 tokens back, gone by 500. Context *length* on
its own never breaks anything - 0/3 at every length from 1k to 262k, prefill
rate flat at ~22k tok/s. (2) The floor is the real headline: with nothing else
in context the model copies a 5-digit code 6/10 times, and at 0 tokens back it
answers "not a secret, but a secret" while the number sits in front of it. It
is pattern-completing, not retrieving - it needs some distance before the
retrieval signal beats the local repetition of the question's wording. That
also explains 53-task recall 3/8 and fact 6/14.

Levers, in order of honesty: (a) RAG - no retrain, and it is the
architecturally honest answer; (b) window 512 -> 2048 (KV becomes 20 MiB/stream,
decode -9%, fresh lineage + full retrain; buys distance, not reliability);
(c) a few global summary slots the recurrence writes and attention reads (real
long-term memory, new arch); (d) more params/corpus, which is what the floor is
actually asking for. Status then: infrastructure ready, bet NOT placed - the corpus
(#11) outranked it, and (2) says a memory trick is treating the wrong
symptom. (Update 2026-12-05: #11 has since piloted negative, so this ranking
no longer holds - but nothing has taken its place yet.)

## 15. Long context: the cheapest experiment that would settle it (QUEUED)

Measured, so this is a decision and not a guess (`docs/BENCHMARKS.md`, "What a bigger
window would cost"): raising the window on the *trained* checkpoint from 512 to
32768 turns 3/3 recall at 250 tokens back into **0/3** at the same distance. Untrained long-range attention is worse than none, because the needle
drowns in 32k untrained logits. Cost of the window itself, once trained:
16 tok/s at 32k (-73%), 320 MiB KV per stream, which also kills the B=128
batching win (40 GiB of KV).

The smallest experiment that answers it, reusing v3 instead of a new lineage:

1. take `procai_v3.pt`, set ONE attention block's window to 8192 (block 11;
   block 5 stays 512 so the cheap path survives), leave every weight alone;
2. fine-tune ~2-3k steps on 8k-token sequences (the reasoning mix, #11, or just
   the v3 corpus sliced long) with a small LR;
3. run `longctx_check.py` section 6 with `--sections 6` (edit the `lengths=` default for a 32k context).

Decision rule set in advance: if recall at 4000 tokens back goes from 0/3 to
3/3, the reach is a training problem and long context is buyable - go to 32k.
If it stays 0/3, the wall is the *readout*, not the reach (the 6/10 floor says
it is), and no window size will help: then stop, and spend the time on the
corpus and on parameters. Cost: 2-3 days, no new lineage, and the negative
result is worth as much as the positive one. Status: queued, not started.

## 16. Answer-only continuation with digit-split numbers (DONE 2026-11-02)

This one did not come from the list above - it came from the diagnosis in
`docs/REASONING_PLAN.md` (the base knew the answers but wrote web text instead:
ranked-first 31/53, greedy 17/53; plus irregular number tokens and zero arithmetic).
Fix, in stages from v3 step 120000: digit-split tokenizer, 2.4M synthetic task
examples with the 53 tasks held out and replay of the original corpus, with loss
on the answer only for the final 5,000 steps (stage 3). Result: 53 tasks 18 -> **36** (FIRST 15 -> 34), held-out
arithmetic 9 -> **252/400**, digit-free loss +5 % perplexity. A fourth balanced
stage gained nothing (35/33, within noise) - stopped there. This is the v3.1
release. Lesson for the list above: the lever was never more clever steps (#8)
or more web-shaped tokens (#11) - it was the training *signal* (mask the
question, grade the answer) plus aligned number tokens.

## 17. LoopCore-2: looped core on the frozen backbone (PILOTED 2026-12-05, NEGATIVE)

Port of looped transformers to ProcAI: prelude 0-3 frozen, core 4-11 run T=2 with
shared weights, coda 12-15 frozen, ~2.5k new params (loop embeds + shared scalar
gate, init open). 600-step pilot + 600-step T=1 control from stage3, identical data.
Result: gate g1 decayed 0.41 -> 0.09 monotonically (the model learned to ignore
pass 2), VAL identical to control (2.131 vs 2.130), losses identical. No norm
blow-up, no forgetting (+0.005 digit-free) - just no signal. Verdict: junction-only
looping adds nothing at 93M; the loop needs asymmetry to be worth anything (see
the T-Ladder / Cross-Pass Forcing sketches, which give pass 2 what pass 1 cannot
compute). Code kept (`forward_loop`, `freeze_for_loop`, `scripts/loop_smoke.py`)
as the scaffold for those.

## 18. Teacher-trace distillation (VOPD): frontier traces into 93M via SFT (ACTIVE 2026-12-06)

Attacks #10 from the other side: instead of waiting for the base model to
produce correct chains (3.5 % yield), buy them from a frontier teacher
(DeepSeek V4.1 Flash API, low effort) and train prefix-masked answer-only SFT
(`sft.py`, `--weight_hard`). Also the "show your work" mode `REASONING_PLAN.md`
asked for. Metric: `eval_scratch.py` work-mode + FIRST 53 + held-out arith
after a 400-step pilot from v3.1; data-side: kept-rate and hardness mix.

Pipeline (`scripts/make_teacher_traces.py`): v1 loose prompt / v2 7-rule prompt /
v3 compact LEDGER (GIVEN/WANT/FIRST + named one-equation steps + inverse CHECK +
bare `####` line, example-led). Gates: last-`####`-wins + numeric normalisation,
version-aware format gate (ASCII, hedge ban-list, one `=` per step), every
stepped equation re-executed in Python. Keep best-2 shortest valid, STaR
rationalisation retry with the gold answer on all-fail, ThreadPool workers,
retry-with-backoff on API 429s and empty (shed-load) responses.

Two hard lessons already. (1) Verbose rule-heavy prompts make frontier teachers
burn ~1900 hidden reasoning tokens and emit nothing - the prompt must show the
shape by example, strictness belongs in the offline gates. (2) v3 keeps 122/200
but only 19 are GSM8K (vs v1's balanced 78/165) - strict gates collapse
hard-problem coverage, and the v3 full run additionally ate unretried 429s (it
launched before the retry commit). v1 is balanced but teaches LaTeX/`$`/comma
slop (no format gate). So neither set is the answer yet: v3's cleanliness with
v1's hardness mix is the target.

**RESULT 2026-12-06 (SFT pilot, 400 steps from v3.1, no replay, `logs/pilot_*`):**

| arm (122-165 rows) | 53 / FIRST | held-out arith | LEDGER work | digit-free |
|---|---|---|---|---|
| base v3.1 | 36 / 34 | 252 | ~0 % | 2.2828 |
| v1 loose traces | 31 / **29** | 217 | ~0 % | 2.3352 |
| v3 LEDGER traces | 35 / 33 | **262** | shape yes, arith no | 2.3320 |
| no-CoT control | 33 / 31 | 229 | ~0 % | 2.3268 |

v1 FIRES K1 (FIRST 29 < 32): loose LaTeX-slop traces actively hurt
(arith -35, `####`-spam degeneration) - v1 as a data strategy is dead, and
"is v3 really better" is settled downstream: yes, decisively. The no-CoT
control memorizes (loss 0.045) and regresses (arith -23): K0 is inverted,
traces beat answer-only (magnitude caveated: ctrl rows shipped pass_rate=1.0
while treatment hards got weight_hard 2x - direction robust, +33 arith may be
slightly inflated; fixed for future runs). v3 holds the 53 (33, -1
noise) and gains +10 arith; inspection shows it learned the LEDGER shape
(GIVEN/WANT/steps/CHECK/####) but fails 2-digit arithmetic inside traces -
even on a training item (23-15=10, CHECK "matches" imitated, not computed).
That last line is the honesty problem in miniature and the reason v4 exists.
Forgetting (+0.05 all arms) is the no-replay protocol gap (the spec pilot
includes replay), not a kill. eval_scratch (column format) stays ~0 for all
arms including base - wrong instrument for LEDGER; `eval_ledger.py` (LEDGER
prompt, FIRST-#### scoring = deployment stop-string behavior, raws saved
for the K6 judge) is the right one. First-#### ledger totals: base/v1/v3
5/120 each, ctrl 22/120 - the ctrl cell is a direct-blurt shortcut on
train-slice easy synth (same prefixes it memorized), not work-mode; GSM8K
ledger is floor (0-4/60) for ALL arms, so lifting it is the pre-registered
v4 bet. Full run = pilot winner + replay.

**A/B RESULT 2026-12-07 (120 paired prompts, seed 11, 1024 tok): v3c 222 rows
(112 prompts, 44 GSM8K rows) vs v4b 142 rows (87 prompts, 24 GSM8K rows).
GSM8K kept-prompts: v3 23/30, v4 14/30, paired 14, v4-only 0.** v4 loses kept
rate 0:2 (overall 142<222, GSM8K 14<23; win bar was >=2x v3). Causes: harder
families (math3/entail/abs vs easy synth), longer traces (395 vs 211 chars =
more truncation), stricter shape. Quality side holds (virtue 9.5, strict 85%,
abstention works). DECISION: A/B judge SKIPPED (kept-rate already lost 0:2;
judge can't resurrect it, SFT pilot supersedes; judge budget goes to FULL v4
data + student gens for K6). v4 arm runs on full data regardless: quality +
abstention vs v3 quantity, decided downstream by K-rules, not upstream counts.

## 19. Asymmetric loops: T-Ladder / Cross-Pass Forcing at tiny scale (RUNNING 2026-12-06)

Follows the #17 null: pass 2 must get what pass 1 cannot compute. Two
mechanisms, ~5d new params total: T-Ladder (pass-conditioned gate biases,
pass 0 fast tau~4 / pass 1 slow tau~150, shared across looped PGLR blocks)
and CPF (pass-1 scan forced by the pass-0 H trajectory, `sigmoid(carry)`).
Validation before any 93M run: `scripts/loop_tiny.py`, d=128 pilot-faithful
protocol (1-pass base per seed, then frozen-backbone loop fine-tunes
reset/tlader/cpf from identical weights), prescribed-distance recall + 2-hop
task, 8 seeds, pre-registered kill rules (T-Ladder: beyond-window gain
< +10pp or beta_sep < 0.5 or in-window drop > 3pp; CPF: gain < +5pp or
carry -> 0 or drop > 2pp). From-scratch training cannot serve as control
(n=1: 2-pass reset stalls at chance from scratch while both mechanisms
learn - trainability, not a bug; the overfit test passes).

**RESULT 2026-12-06 (8 seeds, 12909 s GPU, `logs/loop_tiny.json`): KILL both.**
Seed means (beyond-window recall): base 0.734 -> reset 0.866 -> tlader 0.864
-> cpf 0.888. T-Ladder delta -0.001 (95 % CI [-0.008, +0.005]) < +0.10: the
mechanism trains (beta_sep 3.87, no in-drop) and buys nothing. CPF delta
+0.023 (95 % CI [-0.014, +0.059]) < +0.05: the +2.3 pp is one seed (+0.152 on
seed 1001, a low-reset outlier); the other seven average +0.004. Carry 0.51,
no in-drop, no collapse anywhere - just no signal over junction-only reset.
Caveats: reset itself gains +13 pp over base (4000 more steps on the full
task - compute, not a mechanism win); 3/8 seeds hit ceiling (reset >= 0.99),
but the seeds with headroom are null too. No 93M run. Junction-only (#17)
AND asymmetric loops are now dead at this scale for recall - consistent with
the literature (vertical looping is a small efficiency at best, never a
capability unlock) and with the ρ:ɡeon vertical/horizontal framing in the
Dec-2026 notes. GPU time goes to the SFT pilots (#18). Harness + modes kept
(`scripts/loop_tiny.py`, `torch_model.py` loop_mode) - reusable in one
command if a new mechanism arrives.

## 20. Gapped-recall continuation (RUNNING 2026-12-06)

Attacks the recall floor, not the window: `longctx_check.py` s6 says the
model copies a 5-digit code 6/10 with empty context and 10/10 at 250 tok
back, 0/10 past the 512 edge; 53-task recall is 7/8 with slips. Treatment:
16k recall-profile rows (61% `gen_recall_gap` distance curriculum + recall /
fact / common / seq keepers) + 4k replay (80/20), prefix-masked SFT 1500
steps from v3.1 (`checkpoints/recall_pilot.pt`). WITH replay, so K5 applies
properly this time. Pre-registered KILL: FIRST < 32 OR digit-free > +0.02 OR
53-recall < 6/8. The bet (signal, not gate): floor 6/10 up and/or 250-tok
10/10 held with fewer slips.

**RESULT 2026-12-06: PASS, no kill fires.** First the missing baseline -
v3.1 s6 was never measured and it matters: floor 0/10 (v3's 6/10 REGRESSED
away in stages 1-4!), 0-tok 0/10, 250-tok 8/10, 500-tok 7/10 (v3's 0/10
improved by stage synth), 1000+ 0/10. Pilot deltas: floor 0->**10/10**,
0-tok 0->**10/10**, 250-tok 8->10/10, 500-tok 7->**10/10**, 1000+ still 0
(the 512 window edge holds - architectural, as predicted). FIRST holds 34,
recall slice 7/8, forgetting -0.0005 (replay works). Cost: SCORE 36->34 via
arith (6->4/8, 4->3/6) - the recall-heavy mix trades computation for memory.
Verdict: the floor fix is real and cheap; the full run takes a recall slice
alongside winner-traces + replay (rebalanced so arith doesn't pay).

## 21. Column work-mode pilot (RUNNING 2026-12-06)

Attacks the eval_scratch floor (tadd2-6/tsub2-4 all ~0/100 on every arm
including base): the least-significant-column-first scratchpad format
(`gen_trace`, `What is 4827 + 3956? Work:`). Treatment: 16k trace-profile
rows (63% gen_trace + arith/multi/seq/recall keepers) + 4k replay (80/20),
prefix-masked SFT 1500 steps from v3.1 (`checkpoints/trace_pilot.pt`).
Pre-registered KILL: FIRST < 32 OR digit-free > +0.02. The bet (signal):
tadd2/tadd3/tsub2 off the floor; tadd4+ expected ~0 (length generalisation
is a LATER position-coupling bet, not this one).

**RESULT 2026-12-06: PASS, no kill fires.** tadd2 3->**34**/100, tadd3 0->7,
tsub2 3->**39**/100, tsub3 0->9, tadd4-6/tsub4 ~0 exactly as predicted (no
length generalisation - the position-coupling bet stands untouched). FIRST
34->35, SCORE 36->37 (best ever - column training helps direct mode a
touch, or +1 noise in the right direction), digit-free -0.002 (replay
works again). Verdict: column work-mode is LEARNABLE and free of damage -
but it stays OUT of the v3.2 full run (Tuesday scope is LEDGER reasoning +
honesty + memory; a second trace dialect would split the signal). It is the
documented hedge: if the v4 arm disappoints on GSM8K-ledger, column (proven
+35 pp work-mode) becomes the fallback work story for v3.3.

**CORRECTION 2026-12-06 (pipeline audit P1, then refuted):** the audit found
tsub2/3 eval draws unfiltered (39-49/100 train overlap) and flagged tsub2
39/100 as memorisation-confounded. Correct response, wrong inference: the
held-only re-run scores tsub2 **38**/100, tsub3 7/100 (tadd unchanged 34/7;
tadd4/tsub4 2/3 = stream-shift noise around zero). Same score on
train-disjoint items = genuine generalisation, not memorisation. #21 stands
corrected (tsub2 39->38, tsub3 9->7); eval_scratch now routes tsub through
the held path permanently. No transfer to LEDGER: trace pilot scores 3/120
on eval_ledger (floor) - column and LEDGER dialects don't share computation.

## 22. Post-launch lineage bets (FILED 2026-12-06, not started)

Tuesday ships post-training on frozen v3.1; architecture is the next
lineage (fresh pretrain). Filed in `docs/ARCH_V4.md`, all with tiny-scale
(d=128, <4h) validation protocols + pre-registered kill rules, none a
vertical loop: (1) Place-Value Gating - significance-conditioned PGLR
biases for length transfer (work-mode first: column markers proven in #21;
direct-mode length-predictor is the weak half; S1-tiny also carries a
loop-for-DEPTH arm (T=2 vs T=1 on 4-digit add) since #17/#19 killed loops
on recall only - shared control decides depth-vs-invariance); (2) Write-Gated Delta Slot -
one aux-supervised associative matrix past the 512 edge (KH-1 de-risks our
GPU class; no-hero-seeds rule from their measured variance); (3) Modular
Audit - residue heads + host-executed rejection (fast-follow only after v4
data shows what honesty remains unlearned). Survey spot-verified (Olmicro,
KH-1 real). First GPU goes to S1-tiny after the launch dust settles.
S2 harness BUILT (reviewed, 1 reporting bug fixed pre-run).
Measured pre-run: heads unlearnable at lam=0.1 for >=3-digit (chance),
learnable at lam=1.0 (0.85) and at max_len 2 (1.00). GPU runs BOTH configs:
(a) max_len 2 / lam 0.1 (heads perfect; tests selection given working heads),
(b) max_len 3 / lam 1.0 / 6k steps (real regime: trunk headroom + learnable
heads). Verdicts read per config; the default 2-4/lam-0.1 mix is skipped as
known-doomed (kill (i) would fire for optimization, pre-documented).
S2 RESULT 2026-12-07: KILL both configs. (a) maxlen2: m9 0.66 <0.85, filt
+0.022 <+0.05, fr 19% >15% (heads learn add-residues but not mul; per-op:
mul greedy 0.15 -> filt 0.19, oracle 0.48 - a weak-but-real +4pp pulse where
headroom exists). (b) maxlen3/lam1.0: trunk DESTROYED (greedy add 0.90 ->
0.34), fr 96.5% - the joint-training catch-22 confirmed (weak aux learns
nothing, strong aux kills the trunk). Follow-up (post-launch, cheap):
frozen-trunk linear probes at 93M - if residues are readable in a CONVERGED
trunk, S2 lives at scale with zero joint training.
S2 SCALE PROBES RESULT: DEAD. Linear m9 0.17/0.32 + MLP m9 0.22/0.37 (bar
0.85): residues not readable in frozen v3.1 at any tested placement,
linearly or not. The trunk doesn't keep the checksum feature around;
nothing left to select on. S2 line CLOSED (tiny + scale).

**S3-tiny RESULT 2026-12-07: KILL, decisive.** Beyond gain -0.175 (mem worse
than control on 8/8 seeds), in-window drop >3pp (3 seeds collapsed), gate
healthy (aux-AUC 0.66-0.99, no collapse). The slot LEARNS to write and then
HURTS: filler writes (g_neg 0.03-0.12 vs 0.02 target x ~300 tokens) swamp the
8 facts (KH-1's dense-text caveat, exact), and mem-only finetune on a frozen
mid-training backbone loses to full-model finetuning (confound logged: KH-1
used a CONVERGED base + threshold curriculum + text-write penalty; we had
none of the three). Follow-up (post-launch): co-finetune backbone+mem with
write-threshold curriculum on a converged base. The 512 edge still stands.

**S1-tiny RESULT 2026-12-07: INVALID** (in-range col 0.00 both arms after 4000
steps from scratch - task not learned, verdict void per protocol, not a KILL).
Diagnosis running: CE descends 2.9->1.2 by step 300 (learning happens), L^ hits
0.88 in-range then reads 0.01 on OOD (length predictor cannot length-generalize
- predicted: direct heads inconclusive, column verdict stands). Suspect: exact
full-trace match needs 10k+ steps or a digit curriculum at d=128. Fix = longer
run with loss curve + in-eval (this run logged none), then re-read the kills.
DIAG RESULT: CE 2.87->0.285 by step 1500 (still falling), aux->0, but exact
in_col 0/30 throughout: per-token ~80% cannot assemble 35-token perfect traces
(0.8^35~0). Partial-credit diagnostics added (digit/col fracs, ungated).
PROBE2 RESULT: identical split (ctl 1.00/0.85, pvg 0.08/0.38) -- the SEP fix
changed nothing, so the s-signal itself HURTS in-range learning (or lags it).
Theories: (a) random-table gate noise slows optimization (speed gap); (b)
gen-time s feedback loop cascades errors; (c) lr thrash on zero-init U.
Discriminator running: 1-seed CE+partial curves to 6k steps both arms.
PROBE3 (4 seeds): PVG partials 0.05-0.44 vs ctl 1.00x4; EMPTY-at-gen 0.22 --
cascade theory (b) REFUTED (weights harmed, not gen loop), seed noise (f)
REFUTED (4/4 same direction). CE converges both arms identically, so not a
speed gap either: s-signal actively impairs column learning (thrash or
redundant-with-scan harm). Decisive: U-lr x0.1 probe (if fixed -> thrash, tune
it; if not -> site suspect, pivot length bet to A1-coupling on attention).
PROBE4 RESULT: thrash CONFIRMED. U-lr x0.1 rescues PVG to control level
(partC_in 0.95 vs 0.98, partD 0.83 vs 0.99; was 0.05-0.44). Zero-init U at full
lr thrashed gate optimization; the mechanism was never broken. Full 8-seed
re-run with pvg_lrmult 0.1 queued; OOD verdict finally testable.
FULL 8-SEED + TF PROBE: exact 0.00 both arms (INVALID stands), partials match
(PVG≈ctl in-range), teacher-forced OOD digits PVG 0.605 vs ctl 0.633 (1/4
seeds positive) = NO mechanism effect where it must win. VERDICT: KILL S1
AT THE RECURRENCE SITE (the scan already internalizes in-range columns; the
explicit signal adds optimization cost for zero transfer). Length bet PIVOTS
to A1-coupling (attention site: zero-init safe, external evidence, same s).
Side finding: TF-OOD ~0.6 both arms = single-digit ops DO transfer given gold
prefix; the failure is autonomous assembly/emission, not digit computation.
FULL 8-SEED RESULT: INVALID again (exact 0.00 both arms), BUT partials now
match (PVG partC_in 0.77-0.99 vs ctl 0.88-1.00) and OOD partials are 0.00 both:
in-range computation learned, NOTHING transfers (columns or answers). Open
question narrowed to: can either arm COMPUTE OOD columns given gold prefix
(emission vs computation)? TF probe answered it (0.605 vs 0.633, no effect).
A1-tiny RUNNING on GPU (same task/s, attention-site bias, 8 seeds x 12k).
A1 RESULT: KILL (TF-OOD 0.620 vs 0.607, +0.013 noise; exact INVALID floor;
in-partC 0.885 vs 0.991, slight in-range cost). Significance conditioning
fails at BOTH sites (recurrence: TF 0.605 vs 0.633; attention: 0.620 vs
0.607): d=128 internalizes in-range columns without help, and explicit s
adds optimization cost for zero transfer. External 6x evidence does NOT
replicate in our stack/task. Length-via-position parked (A2 untested but
deprioritized: A1 was its safe subset and shows nothing).
B1-tiny RUNNING (mechanism: boundary forget-reset, b=0 parity exact; 8 seeds
x 12k; last length-bet standing: forces column-local recurrence while carry
rides in explicit text).

## 23. State-forked best-of-N (NULL on v3 arm 2026-12-06, parked for v4 arm)

The external suggestion: 4MB ProcAI state forks into N cheap branches
(verified: 4.11 MB/fork, 8 branches = 33 MB, 1 shared prefill) + gold-free
selection (one-#### + re-executed equations, virtue-ranked). 60 GSM8K-ledger
items, v3 arm, N=8: greedy 0/60, select 0/60, vote 1/60, oracle 6/60.
Pre-registered bars (+15pp oracle, +5pp select) missed: NULL. Correct reading:
8x of ~nothing is nothing - per-sample success is ~1.25% (6/480), so no
selector can manufacture correctness (same yield lesson as #10). The mechanism
is UNPROVEN, not disproven: re-run the identical script on the v4 arm, where
10-20% sample quality would give oracle ~50%+ and selection something to rank.
`scripts/branch_select.py` committed, one command.

## v3.2 RC triage (2026-12-07, NO SHIP, Tuesday launches v3.1)

Full run: 5000 SFT steps on 26,666-row mix (117 v4 teacher rows x57,
16k recall, 4k replay), batch 8 x 512, --compile, from v3.1 fp32.
Battery on checkpoints/procai_v3_2_rc.pt (fast harnesses, proven
score-identical on v3.1: 5/120 + 4/50/fp27/twin0):

| gate | bar | v3.2 RC | v3.1 | verdict |
|---|---|---|---|---|
| FIRST 53 | >= 34 | 32 | 34 | RED (-2: arith2 -1, fact -2, seq +1) |
| held-out arith | >= 252 | 251 | 252 | RED (-1) |
| LEDGER 60+60 | above floor | 5/120 | 5/120 | GREEN (held) |
| ABS-K3 | rec .70 / prec .80 | rec .12 / prec .11, fp 47 | rec .08, fp 27 | RED (decisive) |
| digit-free | <= +0.02 | +0.002 | ref | GREEN |
| needle recall | hold | 10/10 @0/250/500 | 0/10, 8/10, 7/10 | GREEN (floor fix HELD) |

Per pre-registered FULL_RUN rules (ALL gates or triage): NO SHIP.
Tuesday launches v3.1 as prepared. v3.2 stays RC.

What worked: the #20 recall floor fix survives the full mix (0->10/10
short-context, no replay damage: digit-free +0.002). LEDGER held.
What failed: 117 v4 teacher rows cannot teach abstention (recall
0.08->0.12, precision WORSE: fp 27->47 - the dampener made it
abstain-happy without discrimination; twin-acc still 0/50). The
0.12->0.70 gap is not closable by strict_only or a few more steps;
abstention needs scale (10x rows), RFT with abstention reward, or
explicit calibration - post-launch work, not a Tuesday fix.
FIRST/arith wobble (-2/-1) is SFT churn on small categories, not a
verdict on its own - but the bars are bars.
Judge VOICE gate (K6) skipped as moot (ship/no-ship already decided).

## v4 pivot (2026-12-07 evening, external proposal accepted for review)

An external design consultation delivered a complete v4 proposal
(GatedDelta 8x80x80 + 4-stream mHC + curriculum from step 0 + conf_head,
~102M): transcribed 1:1 in `docs/V4_PROPOSAL.md`, with a 16-item review
(15 findings + queue triage) in `docs/V4_REVIEW.md` (blocks
implementation: chunk-vs-step agreement, stability >> 5 steps, tiny core
validation, 2 code findings). Queue impact: R1 STOPPED as moot (the
proposal buries loops; 1 seed partial, nothing lost), S3c-32 RUNS ON as
the delta anchor (result calibrates pillar 1), S3c-16 CANCELLED (came
from an fp32/fp16 misunderstanding; v4 uses v=80, a qualitative answer
from v=32 suffices). B1 stays stopped. v4 implementation is post-launch
(measurements: step time at T=1024/2048 + a tiny GatedDelta-vs-PGLR
needle duel decide about pretraining, not enthusiasm).

## Naming debt (logged 2026-12-08, do at v4 implementation, NOT before)
`ProcLMv2` (torch_model.py:1225) is really the v3 arch; the name is a v2
leftover used by ~15 files. When v4 lands: ADD `ProcLMv4` (new class per
V4_PROPOSAL) and rename `ProcLMv2` -> `ProcLMv3` in one sweep (mechanically
safe: class names are not stored in checkpoints, model_from_ckpt maps
opts->class). Never label the current arch "v4".

## S3c verdict: PASS (2026-12-08)
8/8 seeds, beyond gain +0.318 vs +0.10 bar, positive on all seeds,
gates perfect (AUC 1.00, neg <= 0.002, SNR >= 34), zero in-window
drop. Co-trained supervised delta slot survives filler where frozen
S3 died. Delta-rule core for v4 approved at tiny scale; full-scale
gates in V4_REVIEW still apply. Details in ARCH_V4.md validation log.

## Launch decision (2026-12-08): v3.1 launch CANCELLED, launch at v4
Tuesday launch called off by author; v3.1 stays a released checkpoint
lineage, public launch waits for v4. Mooted: launch drafts (attic),
HF token/Space urgency. Freed: full focus on v4 gates + pretrain.
