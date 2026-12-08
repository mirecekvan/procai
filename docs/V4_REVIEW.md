# ProcAI v4: design review (2026-12-07, BLOCKS implementation)

Subject: `docs/V4_PROPOSAL.md` (4 pasted proposal texts).
Rule: nothing from the proposal gets implemented until every item below
has a DONE/REJECTED verdict with a measurement. Ordered from blocking
to cosmetic.

## Blocking (must pass before any pretraining)

1. **WY chunk math vs stepwise path.** The heart of the proposal
   (`_gated_delta_chunk_wy` + triangular solves + gamma bookkeeping)
   is subtle to the point of likely error. Gate: an independent
   chunk-vs-step agreement test on random tensors (maxdiff < 1e-4
   fp32) + a manual 2-token associativity check across a chunk
   boundary. The proposed smoke test covers it - but it must be
   written and MEASURED by someone other than the code author
   (independent check).
2. **Training stability >> 5 steps.** A smoke test of "5 steps of bf16
   without NaN" proves nothing about 120k steps (solve_triangular +
   Sinkhorn exp + Muon). Gate: a tiny pretrain of at least 2k steps
   (d=128) with loss and gradient-norm curves, no divergences and
   no frozen gates.
3. **Tiny validation of the core hypothesis BEFORE any retrain.** The
   proposal jumps straight to full pretrain. Correct order: d=128
   GatedDelta vs PGLR on the needle task (S3 protocol!) - if the
   delta rule does not win tiny, 80x capacity is arithmetic, not
   learning. The S3c run (on GPU at review time) is the first half
   of that answer.
4. **Dead code in `HybridStreamBlock.forward`.** The line
   `y_in = super().forward(x_in)` is discarded and the whole forward
   is recomputed manually (2x training cost). Removed in
   `V4_PROPOSAL.md`; do not reintroduce at implementation time.
5. **Suspicious `hc_mlp` in `GatedDeltaBlock.forward_chunk_static`.**
   The mixer section calls `hc_mlp.depth_merge` instead of `hc_mix`
   (every other mixer section uses `hc_mix`). Rewritten to `hc_mix`
   in `V4_PROPOSAL.md` with a NOTE comment - verify against the
   original paste before implementing (possible transcription
   misread; path agreement exposes it either way).
6. **`y` reads POST-update state.** In `forward_step_inplace`,
   `y = S@q` is computed only AFTER the current token's write (other
   formulations read S before the write). Not a bug by itself, BUT
   chunk and step must agree exactly (see item 1) or training and
   inference diverge.

## Methodical and factual objections

7. **Curriculum target "20-30% GSM8K" is an aspiration, not a
   projection.** Today: ~2% (LEDGER-GSM8K 1/60). TinyGSM-style
   numbers come from distillation, not from-scratch. Keep the
   target, but the gate is a tiny probe: R2L transfer and
   gapped recall at d=128 must grow WITH the curriculum before
   trusting full-scale numbers.
8. **The calibration head needs a data pipeline, not just code.**
   Twin pairs (real fact vs planted entity) must be mined from the
   corpus (CPU work, parallelizable) + a Brier/BCE target against
   rollouts defined. Without data, `conf_head` is dead weight.
9. **Factual errors in the proposal inputs** (why nothing is taken
   unverified): `attn_at=(4, 9)` instead of `(5, 11)` (self-corrected
   later in the proposal), a "256-token window" instead of 512,
   speed estimates made without knowledge of the current engine.
   Recompute every concrete proposal number (102M, 4.1 MB, 525 MB)
   at implementation time.
10. **Pretrain cost.** v3 cost ~68 h of step time + 4 wall days; v4
    steps will cost more (triangular solves, 4 streams of
    activations). Before launching, measure step time at T=1024/2048
    and VRAM peak (their smoke item 4) and compute a real calendar
    from that - this is a weeks-long project, not an overnight one.

## Verified as correct (by code reading)

11. Shapes in `_project`/rope/masks check out; 4d-dim split, L2
    normalization on q/k, per-head biases (alpha 0.77-0.99 ~ time
    constants 4-66 tokens, beta 0.18 slow starting writes).
12. mHC init is near identity on stream 0 (H_pre ~0.96,
    H_res ~0.99 diag); H_post[0]=1.46 slightly hot but acceptable
    on a random init.
13. Muon split (hc_/conf_head to AdamW) is the right direction;
    check names (`hc_out_weights` contains `hc_` - confirmed).
14. SWA kept on blocks 5, 11 - consistent with the evidence.
15. `E`/`U` handling, `cfg_extra["v4"]`, `embed_step`/`unembed_step`
    wrappers with a `hasattr` fallback - a compatible design that
    breaks none of the v1/v2/v3 paths (verify by test at
    implementation time).

## Queue triage (2026-12-07 evening)

- R1 STOPPED as moot for the new direction (tests loops; the proposal
  bets on streams). Not a verdict - if loops return, it can finish
  (code committed, seed 2000 partial).
- S3c RUNS ON: DeltaSlot is the closest relative of the GatedDelta
  core; the result (especially g_neg/SNR behavior) calibrates trust
  in all of pillar 1. The v=32 and v=16 legs were cut to v=32 alone
  (v=16 came from an fp32/fp16 misunderstanding; v4 uses v=80 anyway,
  so neither matches exactly - the question is qualitative: "does the
  delta rule survive training?", not a number).
- B1 stays stopped (futility, INVALID trajectory).

## Optimizer follow-up (2026-12-08, resolved without GPU)

- Aspect-ratio lr scaling (sqrt(max(1, out/in)), upstream Muon recipe):
  ACCEPTED behind flag. Our muon.py verifiably lacked it. Implemented as
  `Muon(..., aspect_scale=False)` (default = legacy; flag-off is
  bit-identical to the old code on square/tall/wide shapes, flag-on
  scales exactly 1.0/2.0/1.0). A VAL/hour A/B on 10k+ steps decides the
  default. ns_steps stays 3 until that A/B lands (isolated measurement).
- MuonH (hyperspherical pinning): DEFERRED. Needs our own grad-norm
  curves first (train_torch.py already logs pre-clip gnorm every 10
  steps; sft.py now logs it too). No cure without observed disease.
- Stream rms_norm in depth_merge: REJECTED (conflicts with the Sinkhorn
  doubly-stochastic geometry it would overwrite). Pure sum stands.
- MTP heads: REJECTED, prior kill stands (two negative pilots, tied
  -0.36 / split -0.15 VAL, interference confirmed; code stays parked
  behind --mtp). The RFT second-token draft idea depends on a good
  head, which was never demonstrated.

## Gate status (implementation log)

- Gate 1 (WY chunk vs step): DONE 2026-12-08. `scripts/v4_mixer_check.py`
  PASS (20 checks: chunk-vs-step 3.5e-08, chunk sizes 1-96 agree,
  strong-dynamics vs independent loop <= 2.5e-06, mHC smoke green;
  bar 1e-4 fp32). The gate caught one real bug: `k_scaled` used a
  clamped division that corrupted the state carry under mild decay
  (0.65^32 underflows 1e-6; measured 2e-1 errors); fixed via log-space
  ratio, no clamp. Fix verified by the same script.
